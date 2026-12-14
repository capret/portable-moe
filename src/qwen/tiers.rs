//! Bounded host storage. Whole immutable banks permit GPU-side routing.
//! Layer-local RAM slots serve the remaining layers from the original GGUF.
use super::{EXPERT_BYTES, EXPERTS, LAYERS, cache::GATE_BYTES};

#[cfg(test)]
pub(super) const BANK: u64 = (EXPERT_BYTES * EXPERTS) as u64;

/// Byte stride of one expert in each layer. GGUF rows never require padding
/// here because all three supported down formats are whole aligned blocks.
#[derive(Clone, Copy)]
pub(super) struct Widths(pub [usize; LAYERS]);

impl Default for Widths {
    fn default() -> Self {
        Self([EXPERT_BYTES; LAYERS])
    }
}

impl Widths {
    pub fn pool_bytes(self, caps: &[usize; LAYERS]) -> u64 {
        self.0
            .iter()
            .zip(caps)
            .map(|(stride, cap)| (stride * cap) as u64)
            .sum()
    }

    pub fn total(self) -> u64 {
        self.pool_bytes(&[EXPERTS; LAYERS])
    }

    pub fn bank(self, i: usize) -> u64 {
        (self.0[i] * EXPERTS) as u64
    }

    pub fn prefix(self, requested: usize, caps: &[usize; LAYERS], limit: Option<u32>) -> usize {
        let mut bytes = limit.map_or(u64::MAX, |m| u64::from(m) << 20);
        for (i, &c) in caps[..requested].iter().enumerate() {
            if c == EXPERTS {
                continue;
            }
            if bytes < self.bank(i) {
                return i;
            }
            bytes -= self.bank(i);
        }
        requested
    }

    pub fn split(self, limit: Option<u32>, banks: u64, layers: usize) -> [usize; LAYERS] {
        let mut result = [0; LAYERS];
        if layers == LAYERS {
            return result;
        }
        let mut available = (u64::from(limit.unwrap_or_default()) << 20).saturating_sub(banks);
        // Fair rounds keep the host tier balanced across all streamed layers.
        for _ in 0..EXPERTS {
            let before = available;
            for (i, c) in result.iter_mut().enumerate().skip(layers) {
                let bytes = self.0[i] as u64;
                if available >= bytes {
                    *c += 1;
                    available -= bytes;
                }
            }
            if available == before {
                break;
            }
        }
        result
    }
}

#[cfg(test)]
pub(super) fn prefix(requested: usize, caps: &[usize; LAYERS], limit: Option<u32>) -> usize {
    Widths::default().prefix(requested, caps, limit)
}
#[cfg(test)]
fn split(limit: Option<u32>, banks: u64, layers: usize) -> [usize; LAYERS] {
    Widths::default().split(limit, banks, layers)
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

impl Entry {
    fn parts(&self) -> [&[u8]; 3] {
        let (gate, rest) = self.bytes.split_at(GATE_BYTES);
        let (up, down) = rest.split_at(GATE_BYTES);
        [gate, up, down]
    }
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
        self.entries.iter().map(|e| e.bytes.len() as u64).sum()
    }

    /// Resolve hits and admissions in cache order. A miss that bypasses
    /// the host tier returns None so its file read can join a parallel upload.
    pub fn access<'a>(
        &mut self,
        id: usize,
        decode: bool,
        source: impl FnOnce() -> [&'a [u8]; 3],
    ) -> Option<[&[u8]; 3]> {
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
            if !decode || self.capacity == 0 {
                return None;
            }
            let (i, parts) = if self.entries.len() < self.capacity {
                let parts = source();
                let mut bytes = Vec::new();
                if bytes
                    .try_reserve_exact(parts.iter().map(|p| p.len()).sum())
                    .is_err()
                {
                    return None;
                }
                self.entries.push(Entry { id, used: 0, bytes });
                (self.entries.len() - 1, parts)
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
                    return None;
                }
                self.evictions += 1;
                (i, source())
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
        Some(e.parts())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_banks_and_host_rounds_obey_the_byte_limit() {
        let mut w = Widths::default();
        w.0[0] = 4096 * (84 + 84 + 84);
        w.0[1] = 4096 * (84 + 84 + 110);
        let caps = [64; LAYERS];
        assert_eq!(w.prefix(2, &caps, Some(529)), 1);
        assert_eq!(w.prefix(2, &caps, Some(530)), 2);
        for limit in [1, 256, 529, 530, 4096, 12000] {
            let slots = w.split(Some(limit), 0, 0);
            assert!(w.pool_bytes(&slots) <= u64::from(limit) << 20);
            assert!(slots.iter().all(|&c| c <= EXPERTS));
        }
    }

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
        assert_eq!(cache.access(1, true, || panic!()), Some(source()));
        assert!(cache.access(4, false, || panic!()).is_none());
        assert_eq!(cache.evictions, 0);
        assert!(cache.access(3, true, || panic!()).is_none());
        assert_eq!(cache.evictions, 0);
        cache.access(3, true, || [&a[..], &b[..], &c[..]]);
        assert_eq!(cache.access(1, false, || panic!()), Some(source()));
        assert_eq!((cache.hits, cache.reads, cache.evictions), (2, 5, 1));
        assert_eq!(cache.bytes(), 2 * EXPERT_BYTES as u64);
        assert!(cache.entries.iter().all(|e| e.id != 2));
    }
}
