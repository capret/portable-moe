//! Rebudget at idle boundaries only. No queries or weight movement in the token loop.
use super::{CacheLayout, CachePlan, DEFAULT_SLOTS, EXPERTS, Engine, LAYERS};
use crate::gpu::Gpu;
use anyhow::{Result, ensure};

#[cfg(test)]
const UNIT: u64 = super::EXPERT_BYTES as u64;
const MIB: u64 = 1 << 20;
// Require a fresh quiet interval after every change. A few optimistic
// readings following a release are not evidence of sustained capacity.
const RECOVERY_SAMPLES: u8 = 8;

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct CacheRuntime {
    pub active_slots: usize,
    pub stream_bytes: u64,
    pub stream_hits: u64,
    pub gguf_reads: u64,
    pub stream_evictions: u64,
    pub checks: u64,
    pub unavailable: u64,
    pub last_free_bytes: Option<u64>,
    pub shrink_slots: u64,
    pub restored_slots: u64,
    pub allocation_skips: u64,
    pub evicted: u64,
    pub copied_bytes: u64,
    pub unmet_bytes: u64,
}

pub(super) struct Controller {
    reserve: u64,
    future: u64,
    widths: super::tiers::Widths,
    floor: [usize; LAYERS],
    ceiling: [usize; LAYERS],
    healthy: u8,
    stats: CacheRuntime,
}

impl Controller {
    pub(super) fn new(
        plan: &CachePlan,
        ceiling: [usize; LAYERS],
        layout: CacheLayout,
        future: u64,
        widths: super::tiers::Widths,
    ) -> Result<Self> {
        let mut floor = layout.capacities(DEFAULT_SLOTS)?;
        for (lo, hi) in floor.iter_mut().zip(ceiling) {
            // Some full layers have no host bank to fall back to.
            if hi == EXPERTS {
                *lo = hi;
            }
            ensure!(*lo <= hi, "invalid adaptive cache floor");
        }
        Ok(Self {
            reserve: u64::from(plan.reserve_mib.unwrap()) * MIB,
            future,
            widths,
            floor,
            ceiling,
            healthy: 0,
            stats: CacheRuntime::default(),
        })
    }

    fn target(&mut self, mut sizes: [usize; LAYERS], free: u64, unbacked: u64) -> [usize; LAYERS] {
        self.stats.checks += 1;
        self.stats.last_free_bytes = Some(free);
        let needed = self.reserve + unbacked;
        let mut order: [usize; LAYERS] = std::array::from_fn(|i| i);
        if free < needed {
            self.healthy = 0;
            let mut release = needed - free + super::budget::PAD;
            order.sort_by_key(|&i| std::cmp::Reverse(sizes[i] - self.floor[i]));
            for i in order {
                let unit = self.widths.0[i] as u64;
                let cut = (sizes[i] - self.floor[i]).min(release.div_ceil(unit) as usize);
                sizes[i] -= cut;
                release = release.saturating_sub(cut as u64 * unit);
            }
        } else if free >= needed + 512 * MIB {
            self.healthy = self.healthy.saturating_add(1);
            if self.healthy >= RECOVERY_SAMPLES {
                self.healthy = 0;
                // Bound growth and leave room for a live replacement buffer.
                let mut bytes =
                    free - needed - (0..LAYERS).map(|i| self.widths.bank(i)).max().unwrap();
                let mut add = 128;
                order.sort_by_key(|&i| std::cmp::Reverse(self.ceiling[i] - sizes[i]));
                for i in order {
                    let unit = self.widths.0[i] as u64;
                    let n = (self.ceiling[i] - sizes[i])
                        .min(add)
                        .min((bytes / unit) as usize);
                    bytes -= n as u64 * unit;
                    sizes[i] += n;
                    add -= n;
                }
            }
        } else {
            self.healthy = 0;
        }
        sizes
    }
}

impl Engine {
    pub fn cache_runtime(&self) -> CacheRuntime {
        let mut r = self.adaptive.as_ref().map(|a| a.stats).unwrap_or_default();
        for layer in &self.layers {
            r.active_slots += layer.cache.capacity();
            r.stream_bytes += layer.stream.bytes();
            r.stream_hits += layer.stream.hits;
            r.gguf_reads += layer.stream.reads;
            r.stream_evictions += layer.stream.evictions;
        }
        r
    }

    pub(super) fn rebudget(&mut self) -> Result<()> {
        if self.adaptive.is_none() {
            return Ok(());
        }
        let Some(b) = Gpu::open().memory_budget() else {
            let adaptive = self.adaptive.as_mut().unwrap();
            adaptive.stats.unavailable += 1;
            adaptive.healthy = 0;
            return Ok(());
        };
        self.rebudget_from(b.available())
    }

    fn rebudget_from(&mut self, free: u64) -> Result<()> {
        ensure!(
            self.turns.iter().all(Option::is_none),
            "cannot resize during a turn"
        );
        let pool = self.pool_stats();
        let elastic = pool.as_ref().and_then(|p| p.elastic);
        let backed = pool.as_ref().map_or(0, |p| p.gpu_backed_bytes)
            + elastic.map_or(0, |e| e.borrowed_bytes);
        let current = self.base_expert_sizes();
        let a = self.adaptive.as_mut().unwrap();
        let future = a.future.saturating_sub(backed as u64);
        let target = a.target(current, free, future);
        let needed = a.reserve + future;
        if target == current {
            a.stats.unmet_bytes = needed.saturating_sub(free);
            return Ok(());
        }
        // Return outstanding KV loans only if a base allocation changes.
        if elastic.is_some() {
            self.set_elastic_experts(false)?;
        }
        let mut left = free;
        // Driver budgets can reach zero before physical allocation fails.
        // Start with the smallest replacement. Each scoped allocation has
        // to succeed before retiring the original layer. Never use this
        // exception to grow, and stop at the first failed allocation.
        let mut order: [usize; LAYERS] = std::array::from_fn(|i| i);
        order.sort_by_key(|&i| target[i]);
        for i in order {
            let unit = self.weights.widths.0[i] as u64;
            let (old, new) = (current[i], target[i]);
            if new == old {
                continue;
            }
            let result = if new < old || left >= new as u64 * unit {
                self.resize_expert_pool(i, new)?
            } else {
                None
            };
            let stats = &mut self.adaptive.as_mut().unwrap().stats;
            let Some((evicted, copied)) = result else {
                stats.allocation_skips += 1;
                break;
            };
            stats.evicted += evicted as u64;
            stats.copied_bytes += copied;
            stats.shrink_slots += old.saturating_sub(new) as u64;
            stats.restored_slots += new.saturating_sub(old) as u64;
            left = (left + old as u64 * unit).saturating_sub(new as u64 * unit);
        }
        self.adaptive.as_mut().unwrap().stats.unmet_bytes = needed.saturating_sub(left);
        if elastic.is_some() {
            self.set_elastic_experts(true)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn controller() -> Controller {
        Controller {
            widths: Default::default(),
            reserve: 1024 * MIB,
            future: 0,
            floor: [64; LAYERS],
            ceiling: [120; LAYERS],
            healthy: 0,
            stats: CacheRuntime::default(),
        }
    }
    #[test]
    fn pressure_is_measured_in_bytes_across_different_expert_widths() {
        let mut c = controller();
        for (i, width) in c.widths.0.iter_mut().enumerate() {
            *width = 4096 * (168 + if i % 2 == 0 { 84 } else { 110 });
        }
        let old = c.ceiling;
        let new = c.target(old, 900 * MIB, 0);
        let saved = c.widths.pool_bytes(&old) - c.widths.pool_bytes(&new);
        let needed = c.reserve + super::super::budget::PAD - 900 * MIB;
        assert!((needed..needed + UNIT).contains(&saved));
    }

    #[test]
    #[ignore = "local Qwen4 GGUF and FP16 Vulkan matrix adapter"]
    fn tiered_pressure_replay() -> Result<()> {
        use crate::qwen as q;
        let mut loaded = Engine::load_configured(
            std::path::Path::new(q::DEFAULT_DIR),
            q::LoadOptions {
                slots: q::SlotCount::Fixed(112),
                context: q::ContextSize::Fixed(2048),
                gpu_layers: LAYERS,
                expert_host_mib: Some(36 * 312 + 160),
                cache_layout: CacheLayout::Resident,
                short_windows: true,
                prefill_kernel: q::PrefillKernel::F16,
                expert_kernel: q::ExpertKernel::Matrix,
                kv_cache: q::KvCache::F16,
                ..Default::default()
            },
        )?;
        let e = &mut loaded.engine;
        assert_eq!(e.gpu_layers, 39);
        assert_eq!(loaded.cache_plan.resident_layers, 3);
        assert_eq!(
            loaded.cache_plan.host_bank_bytes,
            36 * super::super::tiers::BANK
        );
        e.set_transfer_overlap(true)?;
        e.set_cache_policy(q::CachePolicy::Adaptive);
        let log = q::bench::log_prompt();
        let prompt = [("user", log.as_str())];
        let initial = e.generate(&prompt, 256, 0, |_, _| true)?;
        assert!(initial.output.contains("119") && initial.interleaved_fills > 0);
        loaded.cache_plan.reserve_mib = Some(1024);
        let base = CacheLayout::Resident.capacities(112)?;
        e.adaptive = Some(Controller::new(
            &loaded.cache_plan,
            base,
            CacheLayout::Resident,
            0,
            Default::default(),
        )?);
        // Use real buffers and simulate low headroom without exhausting the device.
        e.rebudget_from(0)?;
        let low = e.cache_runtime();
        assert!(low.shrink_slots > 0 && low.copied_bytes > 0 && low.unmet_bytes == 0);
        assert_eq!(low.active_slots as u64 + low.shrink_slots, 112 * 40);
        assert_eq!(low.allocation_skips, 0);
        assert_eq!(low.shrink_slots, (1152 * MIB).div_ceil(UNIT));
        eprintln!("zero budget {low:?}");
        e.layers[39].cache.invalidate();
        let after = e.generate(&prompt, 256, 0, |_, _| true)?;
        assert_eq!(initial.tokens, after.tokens);
        for _ in 0..10 * RECOVERY_SAMPLES {
            e.rebudget_from(2048 * MIB)?;
        }
        assert_eq!(e.cache_runtime().active_slots, 112 * 40);
        let restored = e.generate(&prompt, 256, 0, |_, _| true)?;
        assert_eq!(initial.tokens, restored.tokens);
        let stats = e.cache_runtime();
        eprintln!("{} tiered pressure {stats:?}", Gpu::open().name());
        assert!(stats.stream_hits > 0 && stats.gguf_reads > 0 && stats.stream_bytes <= 160 * MIB);
        assert_eq!(stats.shrink_slots, stats.restored_slots);
        Ok(())
    }

    #[test]
    fn reclaim_then_require_sustained_headroom() {
        let mut c = controller();
        c.floor[2] = 256;
        c.ceiling[2] = 256;
        let start = c.ceiling;
        let reduced = c.target(start, 1100 * MIB, 400 * MIB);
        assert_eq!(reduced[2], 256);
        assert!(reduced.iter().sum::<usize>() < start.iter().sum::<usize>());
        // A brief rebound followed by a dip restarts the recovery clock.
        for _ in 0..5 {
            assert_eq!(c.target(reduced, 2000 * MIB, 0), reduced);
        }
        assert_eq!(c.target(reduced, 1100 * MIB, 0), reduced);
        for _ in 1..RECOVERY_SAMPLES {
            assert_eq!(c.target(reduced, 2000 * MIB, 0), reduced);
        }
        let grown = c.target(reduced, 2000 * MIB, 0);
        assert_eq!(
            grown.iter().sum::<usize>() - reduced.iter().sum::<usize>(),
            128
        );
        assert_eq!(c.target(grown, 2000 * MIB, 0), grown);
        assert_eq!(c.target(grown, 0, 10000 * MIB), c.floor);
    }
}
