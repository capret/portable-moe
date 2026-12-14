//! Lend unused GPU KV capacity to expert layers. Reclaim in reverse order
//! before mapping a larger batch. Never lend host pages or resize headroom.
use super::{Engine, PAGE, Pool, Result, device, ensure};
#[cfg(test)]
use crate::qwen::EXPERT_BYTES;
use crate::qwen::{EXPERTS, LAYERS, profile::ms, tiers::Widths};
use std::time::Instant;
use wgpu::{ErrorFilter, PollType};

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct ElasticStats {
    pub base_slots: usize,
    pub bonus_slots: usize,
    pub peak_bonus_slots: usize,
    pub borrowed_bytes: usize,
    pub expansions: u64,
    pub contractions: u64,
    pub evicted: u64,
    pub copy_bytes: u64,
    pub resize_ms: f64,
    pub allocation_skips: u64,
}

#[derive(Clone, Copy)]
struct Loan {
    layer: usize,
    base: usize,
    extra: usize,
    /// Cumulative cost including temporary coexistence of both buffers.
    peak: usize,
}

pub(super) struct Elastic {
    loans: Vec<Loan>,
    active: usize,
    blocked: bool,
    pub(super) stats: ElasticStats,
}

impl Elastic {
    #[cfg(test)]
    fn new(base: [usize; LAYERS], limit: usize, bytes: usize) -> Self {
        Self::plan(base, limit * EXPERT_BYTES, bytes, Widths::default())
    }

    fn plan(base: [usize; LAYERS], binding: usize, bytes: usize, widths: Widths) -> Self {
        // Grow a layer at most once. Chunking avoids rebinding every layer
        // for a small KV budget. Small pools need less copy headroom.
        let chunk = bytes
            .div_ceil(widths.0.iter().sum())
            .next_multiple_of(16)
            .max(16);
        let mut order: [_; LAYERS] = std::array::from_fn(|i| i);
        order.sort_by_key(|&i| base[i]);
        let mut extra_total = 0;
        let mut loans = vec![];
        for layer in order {
            let base = base[layer];
            let stride = widths.0[layer];
            let limit = binding / stride;
            let extra = chunk.min(limit.min(EXPERTS).saturating_sub(base));
            if extra == 0 {
                continue;
            }
            let peak = extra_total + (base + extra) * stride;
            if peak > bytes {
                continue;
            }
            loans.push(Loan {
                layer,
                base,
                extra,
                peak,
            });
            extra_total += extra * stride;
        }
        Self {
            loans,
            active: 0,
            blocked: false,
            stats: ElasticStats {
                base_slots: base.iter().sum(),
                ..Default::default()
            },
        }
    }

    fn target(&self, bytes: usize) -> usize {
        let count = self.loans.partition_point(|loan| loan.peak <= bytes);
        if self.blocked {
            count.min(self.active)
        } else {
            count
        }
    }
}

impl Pool {
    /// KV grows by powers of two, independently on each tier. Charge both
    /// already allocated pages and the high water mark of all reservations.
    fn lendable(&self, gpu: usize, page_bytes: usize) -> usize {
        let requested = self.reserved.iter().sum::<usize>().next_power_of_two();
        gpu.saturating_sub(self.backed.max(requested)) * page_bytes
    }
}

impl Engine {
    /// Budget decisions apply to the base pools, excluding short-lived KV loans.
    pub(in crate::qwen) fn base_expert_sizes(&self) -> [usize; LAYERS] {
        let mut base = std::array::from_fn(|i| self.layers[i].cache.capacity());
        if let Some(e) = self.graph.pages.as_ref().and_then(|p| p.elastic.as_ref()) {
            for loan in &e.loans[..e.active] {
                base[loan.layer] = loan.base;
            }
        }
        base
    }

    /// Opt into lending unbacked GPU KV capacity in a continuous engine.
    /// The initial expert allocations remain the guaranteed floor.
    pub fn set_elastic_experts(&mut self, enabled: bool) -> Result<()> {
        let p = self
            .graph
            .pages
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("elastic experts require continuous batching"))?;
        ensure!(
            self.turns.iter().all(Option::is_none),
            "change elastic experts between requests"
        );
        if enabled == p.elastic.is_some() {
            return Ok(());
        }
        if enabled {
            let limits = self.graph.device.limits();
            let limit = limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size) as usize;
            let base = std::array::from_fn(|i| self.layers[i].cache.capacity());
            let bytes =
                self.graph.context.gpu_rows * self.graph.kv_cache.attention_bytes_per_token();
            self.graph.pages.as_mut().unwrap().elastic =
                Some(Elastic::plan(base, limit, bytes, self.weights.widths));
        } else {
            self.resize_experts(0)?;
            self.graph.pages.as_mut().unwrap().elastic = None;
        }
        Ok(())
    }

    pub(in crate::qwen) fn balance_experts(&mut self) -> Result<()> {
        let p = self.graph.pages.as_ref().unwrap();
        let Some(elastic) = &p.elastic else {
            return Ok(());
        };
        let gpu = self.graph.context.gpu_rows / PAGE;
        let target =
            elastic.target(p.lendable(gpu, self.graph.kv_cache.attention_bytes_per_token() * PAGE));
        // Only grow at a cold arena boundary. Reclaim before any KV growth,
        // even if a fresh chat arrives during somebody else's decode.
        if target < elastic.active || (p.backed == 0 && target > elastic.active) {
            self.resize_experts(target)?;
        }
        Ok(())
    }

    /// One replacement at a time. Allocation failure leaves the old bindings intact.
    pub(in crate::qwen) fn resize_expert_pool(
        &mut self,
        index: usize,
        capacity: usize,
    ) -> Result<Option<(usize, u64)>> {
        let graph = &self.graph;
        let stride = self.weights.widths.0[index];
        let scope = graph.device.push_error_scope(ErrorFilter::OutOfMemory);
        let buffer = device::storage(&graph.device, "resized expert slots", capacity * stride);
        if cubecl::future::block_on(scope.pop()).is_some() {
            return Ok(None);
        }
        let layer = &mut self.layers[index];
        let mut encoder = graph.encoder();
        let mut copied = 0;
        let evicted = layer.cache.resize(capacity, |src, dst, count| {
            let bytes = (count * stride) as u64;
            encoder.copy_buffer_to_buffer(
                &layer.pool,
                (src * stride) as u64,
                &buffer,
                (dst * stride) as u64,
                bytes,
            );
            copied += bytes;
        });
        graph.queue.submit([encoder.finish()]);
        layer.replace_pool(graph, &self.weights, buffer);
        // Old bindings must actually retire before allocating another
        // replacement. Otherwise several old pools can coexist in flight.
        graph.device.poll(PollType::wait_indefinitely())?;

        Ok(Some((evicted, copied)))
    }

    fn resize_experts(&mut self, target: usize) -> Result<()> {
        loop {
            let graph = &self.graph;
            let e = graph.pages.as_ref().unwrap().elastic.as_ref().unwrap();
            if e.active == target {
                return Ok(());
            }
            let grow = e.active < target;
            let loan = e.loans[if grow { e.active } else { e.active - 1 }];
            let capacity = loan.base + if grow { loan.extra } else { 0 };
            let start = Instant::now();
            let Some((evicted, copied)) = self.resize_expert_pool(loan.layer, capacity)? else {
                ensure!(grow, "cannot reclaim expert memory for KV");
                let e = self.graph.pages.as_mut().unwrap().elastic.as_mut().unwrap();
                e.blocked = true;
                e.stats.allocation_skips += 1;
                return Ok(());
            };
            let e = self.graph.pages.as_mut().unwrap().elastic.as_mut().unwrap();
            let s = &mut e.stats;
            if grow {
                e.active += 1;
                s.expansions += 1;
                s.bonus_slots += loan.extra;
                s.peak_bonus_slots = s.peak_bonus_slots.max(s.bonus_slots);
            } else {
                e.active -= 1;
                s.contractions += 1;
                s.bonus_slots -= loan.extra;
            }
            let bytes = loan.extra * self.weights.widths.0[loan.layer];
            if grow {
                s.borrowed_bytes += bytes;
            } else {
                s.borrowed_bytes -= bytes;
            }
            s.evicted += evicted as u64;
            s.copy_bytes += copied;
            s.resize_ms += ms(start);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometric_growth_and_retained_backing_are_charged() {
        let mut p = Pool::new(128 * PAGE, 0, 2, 8);
        p.reserve(0, 33 * PAGE);
        p.reserve(1, 4 * PAGE);
        assert_eq!(p.lendable(96, 1024), 32 * 1024);
        p.backed = 70;
        assert_eq!(p.lendable(96, 1024), 26 * 1024);
        p.reserve(1, 32 * PAGE);
        assert_eq!(p.lendable(96, 1024), 0);
        p.backed = 112;
        assert_eq!(p.lendable(96, 1024), 0);
    }

    #[test]
    fn every_resize_including_rollback_fits_the_envelope() {
        for base in [
            [8; LAYERS],
            [255; LAYERS],
            std::array::from_fn(|i| 64 + i * 3),
        ] {
            let e = Elastic::new(base, 256, 4096 * EXPERT_BYTES);
            for free in (0..4097).step_by(11) {
                let count = e.target(free * EXPERT_BYTES);
                let mut extra = 0;
                for loan in &e.loans[..count] {
                    extra += loan.extra;
                    assert!(extra + loan.base <= free);
                    assert!(loan.extra + loan.base <= 256);
                }
                for loan in e.loans[..count].iter().rev() {
                    assert!(extra + loan.base <= free);
                    extra -= loan.extra;
                }
                assert_eq!(extra, 0);
            }
        }
        let e = Elastic::new([64; LAYERS], 70, 100 * EXPERT_BYTES);
        assert_eq!(e.target(70 * EXPERT_BYTES), 1);
        assert_eq!(e.loans[0].extra, 6);
        assert!(
            Elastic::new([64; LAYERS], 64, usize::MAX / 8)
                .loans
                .is_empty()
        );
    }
}
