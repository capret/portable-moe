//! Per-generation immutable device weights. Reserve space for the head
//! independently of prefill order. A scan larger than the budget must not
//! evict all the weights just before their next use.
use crate::gpu::MemoryBudget;
use anyhow::Result;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub layer: Option<usize>, // None is the vocabulary projection.
    pub name: String,         // Includes the expert ID for routed matrices.
    pub first: usize,         // Global row, including the input group offset.
    pub shape: [usize; 2],
    pub bits: u32,
}

const EXPERT_BYTES: u64 = super::experts::EXPERT_BYTES as u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Route {
    layer: usize,
    id: usize,
}

impl Route {
    fn keys(self) -> [Key; 3] {
        let Self { layer, id } = self;
        use super::experts::HIDDEN;
        use crate::deepseek::WIDTH;
        [1, 3, 2].map(|part| Key {
            layer: Some(layer),
            name: format!("ffn.experts.{id}.w{part}"),
            first: 0,
            shape: if part == 2 {
                [WIDTH, HIDDEN]
            } else {
                [HIDDEN, WIDTH]
            },
            bits: 4,
        })
    }
}

impl Key {
    fn whole_route(&self) -> Option<Route> {
        if self.bits != 4
            || self.first != 0
            || (self.shape[0] * self.shape[1] / 32 * 17) as u64 != EXPERT_BYTES / 3
        {
            return None;
        }
        let (id, _) = self.name.strip_prefix("ffn.experts.")?.split_once('.')?;
        Some(Route {
            layer: self.layer?,
            id: id.parse().ok()?,
        })
    }
}

#[derive(Clone, Copy, Default, Serialize)]
pub struct WeightStats {
    pub budget_bytes: u64,
    pub resident_bytes: u64,
    pub uploaded_bytes: u64,
    pub reused_bytes: u64,
    pub hits: u64,
    pub expert_resident_bytes: u64,
    pub expert_reused_bytes: u64,
    pub expert_uploaded_bytes: u64,
    pub expert_file_skips: u64,
    pub expert_evictions: u64,
}

pub struct Cache<T> {
    entries: HashMap<Key, T>,
    seen_experts: HashSet<Key>,
    // Unpaced projections admit complete experts. A score counts use,
    // while the last position breaks ties in favor of recent demand.
    hot: HashSet<Route>,
    scores: HashMap<Route, (u32, usize)>,
    position: usize,
    head_free: u64,
    block_free: u64,
    pub stats: WeightStats,
}

// Unknown headroom means streaming. A user cap can only reduce retention.
fn budget(sample: Option<MemoryBudget>, cap_mib: Option<u32>) -> u64 {
    let Some(sample) = sample else { return 0 };
    let free = sample
        .available()
        .saturating_sub(u64::from(sample.reserve_mib()) << 20);
    // Leave the adapter reserve plus a quarter of the remainder for
    // transient uploads, KV history and concurrent users of this heap.
    (free / 4 * 3).min(u64::from(cap_mib.unwrap_or(u32::MAX)) << 20)
}

impl<T: Clone> Cache<T> {
    pub fn new(
        sample: Option<MemoryBudget>,
        cap_mib: Option<u32>,
        repeat_head: bool,
        repeat_blocks: bool,
    ) -> Self {
        let bytes = budget(sample, cap_mib);
        let head_free = if repeat_head {
            let share = if repeat_blocks { bytes / 3 } else { bytes };
            share.min((super::super::head::VOCAB * super::super::WIDTH * 2) as u64)
        } else {
            0
        };
        let block_free = if repeat_blocks { bytes - head_free } else { 0 };
        Self {
            entries: HashMap::new(),
            seen_experts: HashSet::new(),
            hot: HashSet::new(),
            scores: HashMap::new(),
            position: 0,
            head_free,
            block_free,
            stats: WeightStats {
                budget_bytes: head_free + block_free,
                ..Default::default()
            },
        }
    }

    pub fn next_position(&mut self, sample: Option<MemoryBudget>) {
        self.position += 1;
        if self.position.is_multiple_of(16) {
            for (score, _) in self.scores.values_mut() {
                *score /= 2;
            }
        }
        // Never grow beyond the startup ceiling. On external memory
        // pressure, release cold experts before another position runs.
        if let Some(sample) = sample {
            let reserve = u64::from(sample.reserve_mib()) << 20;
            let mut need = reserve.saturating_sub(sample.available());
            if need > 0 {
                self.stats.budget_bytes -= self.block_free;
                self.block_free = 0;
                while need > 0 && !self.hot.is_empty() {
                    let cold = self.coldest(None).unwrap();
                    self.evict(cold);
                    need = need.saturating_sub(EXPERT_BYTES);
                    self.block_free -= EXPERT_BYTES;
                    self.stats.budget_bytes -= EXPERT_BYTES;
                }
            }
        }
    }

    fn coldest(&self, except_layer: Option<usize>) -> Option<Route> {
        self.hot
            .iter()
            .copied()
            .filter(|r| Some(r.layer) != except_layer)
            .min_by_key(|r| (self.scores[r], *r))
    }

    fn evict(&mut self, victim: Route) {
        for key in victim.keys() {
            let entry = self.entries.remove(&key);
            debug_assert!(entry.is_some());
        }
        self.hot.remove(&victim);
        self.block_free += EXPERT_BYTES;
        self.stats.expert_resident_bytes -= EXPERT_BYTES;
        self.stats.resident_bytes -= EXPERT_BYTES;
        self.stats.expert_evictions += 1;
    }

    // Called before the layer's I/O tasks launch. Reserve three matrices
    // together. Never evict a route already scheduled by the same layer.
    pub fn expert(&mut self, layer: usize, id: usize) -> Option<[T; 3]> {
        let route = Route { layer, id };
        let rank = self.scores.entry(route).or_default();
        rank.0 += 1;
        rank.1 = self.position;
        let score = rank.0;
        if self.hot.contains(&route) {
            self.stats.hits += 3;
            self.stats.expert_file_skips += 1;
            self.stats.reused_bytes += EXPERT_BYTES;
            self.stats.expert_reused_bytes += EXPERT_BYTES;
            return Some(route.keys().map(|k| self.entries[&k].clone()));
        }
        if score < 2 {
            return None;
        }
        if self.block_free < EXPERT_BYTES
            && let Some(cold) = self.coldest(Some(layer))
        {
            let (uses, last) = self.scores[&cold];
            if score > uses || (score == uses && last + 1 < self.position) {
                self.evict(cold);
            }
        }
        if self.block_free >= EXPERT_BYTES {
            self.block_free -= EXPERT_BYTES;
            self.hot.insert(route);
        }
        None
    }

    pub fn get_or_upload(
        &mut self,
        key: Key,
        bytes: u64,
        upload: impl FnOnce(bool) -> Result<T>,
    ) -> Result<T> {
        let routed = key.name.starts_with("ffn.experts.");
        if let Some(value) = self.entries.get(&key) {
            if routed {
                self.stats.expert_reused_bytes += bytes;
            }
            self.stats.hits += 1;
            self.stats.reused_bytes += bytes;
            return Ok(value.clone());
        }

        let free = if key.layer.is_none() {
            &mut self.head_free
        } else {
            &mut self.block_free
        };
        // Let always-used projections fill first. A routed chunk must
        // appear twice before admission, so a one-off route cannot pollute the cache.
        let whole = key.whole_route();
        let retain = match whole {
            Some(route) => self.hot.contains(&route),
            None => bytes <= *free && (!routed || self.seen_experts.contains(&key)),
        };
        let value = upload(retain)?;
        self.stats.uploaded_bytes += bytes;
        if routed {
            self.stats.expert_uploaded_bytes += bytes;
            if retain {
                self.stats.expert_resident_bytes += bytes;
                self.seen_experts.remove(&key);
            } else if whole.is_none() && bytes <= *free {
                self.seen_experts.insert(key.clone());
            }
        }
        if retain {
            if whole.is_none() {
                *free -= bytes;
            }
            self.stats.resident_bytes += bytes;
            self.entries.insert(key, value.clone());
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn memory() -> MemoryBudget {
        MemoryBudget {
            heap_bytes: 8192 * MIB,
            budget_bytes: 7000 * MIB,
            usage_bytes: 1000 * MIB,
            dedicated_used_bytes: Some(4096 * MIB),
        }
    }

    fn key(layer: Option<usize>, first: usize) -> Key {
        Key {
            layer,
            first,
            name: "test".into(),
            shape: [1024, 1024],
            bits: 8,
        }
    }

    #[test]
    fn budgets_leave_headroom_and_respect_a_lower_cap() {
        assert_eq!(budget(None, Some(256)), 0);
        assert_eq!(budget(Some(memory()), None), 2304 * MIB);
        assert_eq!(budget(Some(memory()), Some(128)), 128 * MIB);
        assert_eq!(budget(Some(memory()), Some(0)), 0);
        assert_eq!(
            budget(
                Some(MemoryBudget {
                    usage_bytes: 6600 * MIB,
                    ..memory()
                }),
                None
            ),
            0
        );
    }

    #[test]
    fn separate_pools_and_global_rows_prevent_aliasing_and_scan_churn() -> Result<()> {
        let mut c = Cache::new(Some(memory()), Some(3), true, true);
        for i in 0..2 {
            for (n, k) in [
                key(Some(1), 0),
                key(Some(1), 1024),
                key(Some(2), 0),
                key(None, 0),
            ]
            .into_iter()
            .enumerate()
            {
                let value = c.get_or_upload(k, MIB, |_| Ok(n + 10 * i))?;
                assert_eq!(value, if n == 2 { n + 10 * i } else { n });
            }
        }
        assert_eq!(c.stats.reused_bytes, 3 * MIB);
        assert_eq!(c.stats.uploaded_bytes, 5 * MIB);
        assert_eq!(c.stats.resident_bytes, 3 * MIB);
        Ok(())
    }

    #[test]
    fn replay_avoids_one_use_blocks_and_failed_uploads_are_never_cached() -> Result<()> {
        let mut c = Cache::new(Some(memory()), Some(10), true, false);
        assert!(
            c.get_or_upload(key(None, 0), MIB, |_| anyhow::bail!("failed"))
                .is_err()
        );
        for i in 0..2 {
            assert_eq!(c.get_or_upload(key(Some(0), 0), MIB, |_| Ok(i))?, i);
            assert_eq!(c.get_or_upload(key(None, 0), MIB, |_| Ok(i))?, 0);
        }
        assert_eq!(c.stats.hits, 1);
        assert_eq!(c.stats.uploaded_bytes, 3 * MIB);
        Ok(())
    }

    fn visit(c: &mut Cache<usize>, route: Route) -> Result<bool> {
        if let Some(hit) = c.expert(route.layer, route.id) {
            assert_eq!(hit, [1, 3, 2]);
            return Ok(true);
        }
        for (k, part) in route.keys().into_iter().zip([1, 3, 2]) {
            assert_eq!(k.whole_route(), Some(route));
            c.get_or_upload(k, EXPERT_BYTES / 3, |_| Ok(part))?;
        }
        Ok(false)
    }

    #[test]
    fn hot_experts_replace_stale_groups_and_shrink_under_pressure() -> Result<()> {
        let a = Route { layer: 1, id: 5 };
        let b = Route { layer: 2, id: 5 };
        let mut c = Cache::new(Some(memory()), Some(18), false, true);
        for _ in 0..2 {
            c.next_position(None);
            assert!(!visit(&mut c, a)?);
            assert!(!visit(&mut c, b)?);
        }
        assert!(c.hot.contains(&a));
        assert_eq!(c.stats.resident_bytes, EXPERT_BYTES);
        c.next_position(None);
        assert!(!visit(&mut c, b)?);
        assert!(!c.hot.contains(&a));
        c.next_position(None);
        assert!(visit(&mut c, b)?);
        assert_eq!(c.stats.expert_file_skips, 1);
        assert_eq!(c.stats.expert_reused_bytes, EXPERT_BYTES);
        c.next_position(Some(MemoryBudget {
            usage_bytes: 6990 * MIB,
            ..memory()
        }));
        assert_eq!(c.stats.expert_evictions, 2);
        assert_eq!(c.stats.resident_bytes, 0);
        assert_eq!(c.stats.budget_bytes, 0);
        assert!(!visit(&mut c, b)?);
        Ok(())
    }

    #[test]
    fn whole_expert_is_never_partially_admitted() -> Result<()> {
        let mut c = Cache::new(Some(memory()), Some(17), false, true);
        for _ in 0..20 {
            c.next_position(None);
            assert!(!visit(&mut c, Route { layer: 1, id: 7 })?);
        }
        assert_eq!(c.stats.resident_bytes, 0);
        assert_eq!(c.stats.expert_uploaded_bytes, 20 * EXPERT_BYTES);
        Ok(())
    }

    #[test]
    fn repeated_expert_has_to_earn_admission() -> Result<()> {
        let mut c = Cache::new(Some(memory()), None, false, true);
        for i in 0..3 {
            for id in [9, 12] {
                let mut k = key(Some(1), 0);
                k.name = format!("ffn.experts.{id}.w1");
                assert_eq!(c.get_or_upload(k, MIB, |_| Ok((id, i)))?, (id, i.min(1)));
            }
        }
        assert_eq!(c.stats.hits, 2);
        Ok(())
    }
}
