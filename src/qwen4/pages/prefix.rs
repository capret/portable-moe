//! Copy a complete idle checkpoint into independently owned pages. Each
//! chat keeps its own reservation, so trim, cancellation and migration
//! remain local to the destination.
use super::{Engine, PAGE, Result, ensure};
use crate::qwen4::{LAYERS, layer::LIVE_WORDS};

#[derive(Default, Debug, Clone, Copy, serde::Serialize)]
pub struct PrefixStats {
    pub copies: u64,
    pub tokens: u64,
    pub bytes: u64,
}

impl Engine {
    /// Only enable within a trusted group of sessions. Cache timing can
    /// reveal whether a complete matching prompt has been seen before.
    pub fn set_prefix_sharing(&mut self, enabled: bool) -> Result<()> {
        let pool = self
            .graph
            .pages
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("prefix sharing requires continuous batching"))?;
        ensure!(
            self.turns.iter().all(Option::is_none),
            "change prefix sharing between requests"
        );
        if enabled != pool.prefixes.is_some() {
            pool.prefixes = enabled.then(PrefixStats::default);
        }
        Ok(())
    }

    pub(in crate::qwen4) fn copy_prefix(
        &mut self,
        from: usize,
        to: usize,
        count: usize,
    ) -> Result<()> {
        let pages = count.div_ceil(PAGE);
        ensure!(
            from != to && self.graph.pages.as_ref().unwrap().pages[from].len() == pages,
            "incomplete prefix checkpoint"
        );
        // Forget any shorter destination mapping and its migration history.
        self.graph.pages.as_mut().unwrap().truncate(to, 0);
        // Admission can increase reservations before the next tick.
        self.balance_experts()?;
        self.map_rows(to, count)?;
        let graph = &self.graph;
        let pool = graph.pages.as_ref().unwrap();
        let groups = graph.session_buffers.as_ref().unwrap();
        let mut encoder = graph.encoder();
        let mut bytes = 0;
        // Recurrent layers are installed first. Verification scratch is
        // overwritten on each pass. All subsequent groups are draft rings.
        for (i, group) in groups.iter().enumerate() {
            let size = if i < LAYERS * 3 / 4 {
                (LIVE_WORDS * 4) as u64
            } else {
                group[from].size()
            };
            encoder.copy_buffer_to_buffer(&group[from], 0, &group[to], 0, size);
            bytes += size;
        }
        let gpu = graph.context.gpu_rows / PAGE;
        let size = graph.kv_cache.attention_bytes(PAGE) as u64;
        let scratch = (graph.logits * 4) as u64;
        debug_assert!(scratch + size <= graph.scratch.size());
        for layer in self.layers.iter().skip(3).step_by(4) {
            let location = |id: usize| {
                if id < gpu {
                    (&layer.state, id as u64 * size)
                } else {
                    (&graph.host_kv[&layer.state], (id - gpu) as u64 * size)
                }
            };
            for (&src, &dst) in pool.pages[from].iter().zip(&pool.pages[to]) {
                let (a, x) = location(src);
                let (b, y) = location(dst);
                if a == b {
                    // wgpu forbids same-buffer copies even for disjoint ranges.
                    encoder.copy_buffer_to_buffer(a, x, &graph.scratch, scratch, size);
                    encoder.copy_buffer_to_buffer(&graph.scratch, scratch, b, y, size);
                } else {
                    encoder.copy_buffer_to_buffer(a, x, b, y, size);
                }
                bytes += size;
            }
        }
        graph.queue.submit([encoder.finish()]);
        let stats = self
            .graph
            .pages
            .as_mut()
            .unwrap()
            .prefixes
            .as_mut()
            .unwrap();
        stats.copies += 1;
        stats.tokens += count as u64;
        stats.bytes += bytes;
        Ok(())
    }
}
