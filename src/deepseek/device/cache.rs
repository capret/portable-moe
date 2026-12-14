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

#[derive(Clone, Copy, Default, Serialize)]
pub struct WeightStats {
    pub budget_bytes: u64,
    pub resident_bytes: u64,
    pub uploaded_bytes: u64,
    pub reused_bytes: u64,
    pub hits: u64,
}

pub struct Cache<T> {
    entries: HashMap<Key, T>,
    seen_experts: HashSet<Key>,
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
    (free / 4).min(u64::from(cap_mib.unwrap_or(u32::MAX)) << 20)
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
            head_free,
            block_free,
            stats: WeightStats {
                budget_bytes: head_free + block_free,
                ..Default::default()
            },
        }
    }

    pub fn get_or_upload(
        &mut self,
        key: Key,
        bytes: u64,
        upload: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        if let Some(value) = self.entries.get(&key) {
            self.stats.hits += 1;
            self.stats.reused_bytes += bytes;
            return Ok(value.clone());
        }
        let value = upload()?;
        self.stats.uploaded_bytes += bytes;
        let free = if key.layer.is_none() {
            &mut self.head_free
        } else {
            &mut self.block_free
        };
        // Let always-used projections fill first. A routed chunk must
        // appear twice before admission, so a one-off route cannot pollute the cache.
        if bytes <= *free
            && (!key.name.starts_with("ffn.experts.") || !self.seen_experts.insert(key.clone()))
        {
            *free -= bytes;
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
        assert_eq!(budget(Some(memory()), None), 768 * MIB);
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
                let value = c.get_or_upload(k, MIB, || Ok(n + 10 * i))?;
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
            c.get_or_upload(key(None, 0), MIB, || anyhow::bail!("failed"))
                .is_err()
        );
        for i in 0..2 {
            assert_eq!(c.get_or_upload(key(Some(0), 0), MIB, || Ok(i))?, i);
            assert_eq!(c.get_or_upload(key(None, 0), MIB, || Ok(i))?, 0);
        }
        assert_eq!(c.stats.hits, 1);
        assert_eq!(c.stats.uploaded_bytes, 3 * MIB);
        Ok(())
    }

    #[test]
    fn repeated_expert_has_to_earn_admission() -> Result<()> {
        let mut c = Cache::new(Some(memory()), None, false, true);
        for i in 0..3 {
            for id in [9, 12] {
                let mut k = key(Some(1), 0);
                k.name = format!("ffn.experts.{id}.w1");
                assert_eq!(c.get_or_upload(k, MIB, || Ok((id, i)))?, (id, i.min(1)));
            }
        }
        assert_eq!(c.stats.hits, 2);
        Ok(())
    }
}
