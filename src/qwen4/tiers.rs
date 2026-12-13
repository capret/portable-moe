//! Bounded host storage. Whole immutable banks permit GPU-side routing.
//! Layer-local RAM slots serve the remaining layers from the original GGUF.
use super::{EXPERT_BYTES, EXPERTS, LAYERS, cache::GATE_BYTES, routing::Experts};

pub(super) const BANK: u64 = (EXPERT_BYTES * EXPERTS) as u64;

pub(super) fn prefix(requested: usize, caps: &[usize; LAYERS], limit: Option<u32>) -> usize {
    let mut bytes = limit.map_or(u64::MAX, |m| u64::from(m) << 20);
    for (i, &c) in caps[..requested].iter().enumerate() {
        if c == EXPERTS {
            continue;
        }
        if bytes < BANK {
            return i;
        }
        bytes -= BANK;
    }
    requested
}

pub(super) fn split(limit: Option<u32>, banks: u64, layers: usize) -> [usize; LAYERS] {
    let mut result = [0; LAYERS];
    if layers == LAYERS {
        return result;
    }
    let available = (u64::from(limit.unwrap_or_default()) << 20).saturating_sub(banks);
    let n = (available / EXPERT_BYTES as u64).min(((LAYERS - layers) * EXPERTS) as u64) as usize;
    for (i, c) in result[layers..].iter_mut().enumerate() {
        *c = n / (LAYERS - layers) + usize::from(i < n % (LAYERS - layers));
    }
    result
}

#[derive(Default)]
pub(super) struct StreamCache {
    capacity: usize,
    entries: Vec<Entry>,
    frequency: Vec<u8>,
    clock: u64,
    pub hits: u64,
    pub reads: u64,
    pub evictions: u64,
}

struct Entry {
    id: usize,
    used: u64,
    bytes: Vec<u8>,
}

impl StreamCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            frequency: if capacity == 0 {
                Vec::new()
            } else {
                vec![0; EXPERTS]
            },
            ..Self::default()
        }
    }
    pub fn bytes(&self) -> u64 {
        (self.entries.len() * EXPERT_BYTES) as u64
    }

    // Prompt scans may reuse existing entries but must not displace the
    // decode working set. Never read the mapped weight bytes on a RAM hit.
    pub fn parts<'a>(
        &'a mut self,
        experts: &Experts<'a>,
        id: usize,
        decode: bool,
    ) -> [&'a [u8]; 3] {
        self.access(id, decode, || experts.parts(id))
    }

    fn access<'a>(
        &'a mut self,
        id: usize,
        decode: bool,
        source: impl FnOnce() -> [&'a [u8]; 3],
    ) -> [&'a [u8]; 3] {
        // Count only demand that reached this tier during decode. Age
        // history so one old topic cannot monopolize the RAM cache.
        if decode && self.capacity > 0 {
            self.clock += 1;
            if self.clock.is_multiple_of(EXPERTS as u64) {
                for count in &mut self.frequency {
                    *count >>= 1;
                }
            }
            self.frequency[id] = self.frequency[id].saturating_add(1);
        }
        let slot = if let Some(i) = self.entries.iter().position(|e| e.id == id) {
            self.hits += 1;
            i
        } else {
            self.reads += 1;
            let parts = source();
            if !decode || self.capacity == 0 {
                return parts;
            }
            let i = if self.entries.len() < self.capacity {
                let mut bytes = Vec::new();
                if bytes.try_reserve_exact(EXPERT_BYTES).is_err() {
                    return parts;
                }
                self.entries.push(Entry { id, used: 0, bytes });
                self.entries.len() - 1
            } else {
                let (i, victim) = self
                    .entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| (self.frequency[e.id], e.used))
                    .unwrap();
                // Keep the incumbent on ties. Replacing it would copy a
                // whole expert into RAM for an unproven single-use miss.
                if self.frequency[id] <= self.frequency[victim.id] {
                    return parts;
                }
                self.evictions += 1;
                i
            };
            let entry = &mut self.entries[i];
            entry.id = id;
            entry.bytes.clear();
            for part in parts {
                entry.bytes.extend_from_slice(part);
            }
            i
        };
        let e = &mut self.entries[slot];
        if decode {
            e.used = self.clock;
        }
        let (gate, rest) = e.bytes.split_at(GATE_BYTES);
        let (up, down) = rest.split_at(GATE_BYTES);
        [gate, up, down]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bank_limits_count_only_real_allocations() {
        let mut caps = [112; LAYERS];
        caps[0] = 256;
        caps[2] = 256;
        assert_eq!(prefix(40, &caps, Some(0)), 1);
        assert_eq!(prefix(40, &caps, Some(312)), 3);
        assert_eq!(prefix(40, &caps, Some(311)), 1);
        assert_eq!(prefix(40, &caps, None), 40);
        for mib in [0, 10, 312, 8000, 11400, 12480, u32::MAX] {
            let n = prefix(40, &caps, Some(mib));
            let banks = caps[..n].iter().filter(|&&c| c < 256).count() as u64 * BANK;
            let slots = split(Some(mib), banks, n);
            assert!(slots[..n].iter().all(|&v| v == 0));
            assert!(slots.iter().all(|&v| v <= EXPERTS));
            assert!(
                banks + (slots.iter().sum::<usize>() * EXPERT_BYTES) as u64
                    <= (u64::from(mib) << 20)
            );
        }
    }

    #[test]
    fn host_hits_avoid_file_reads_and_scans_do_not_evict() {
        let a = vec![1; GATE_BYTES];
        let b = vec![2; GATE_BYTES];
        let c = vec![3; EXPERT_BYTES - 2 * GATE_BYTES];
        let source = || [&a[..], &b[..], &c[..]];
        let mut cache = StreamCache::new(2);
        cache.access(1, true, || [&a[..], &b[..], &c[..]]);
        cache.access(2, true, || [&a[..], &b[..], &c[..]]);
        assert_eq!(cache.access(1, true, || panic!()), source());
        cache.access(4, false, || [&a[..], &b[..], &c[..]]);
        assert_eq!(cache.evictions, 0);
        cache.access(3, true, || [&a[..], &b[..], &c[..]]);
        assert_eq!(cache.evictions, 0);
        cache.access(3, true, || [&a[..], &b[..], &c[..]]);
        assert_eq!(cache.access(1, false, || panic!()), source());
        assert_eq!((cache.hits, cache.reads, cache.evictions), (2, 5, 1));
        assert_eq!(cache.bytes(), 2 * EXPERT_BYTES as u64);
        assert!(cache.entries.iter().all(|e| e.id != 2));
    }
}
