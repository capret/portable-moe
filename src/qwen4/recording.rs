//! Record the next direct target step while the GPU executes the current one.
//! wgpu consumes a command buffer on submit. Keep at most one unsubmitted
//! buffer for each observed width, scoped to the current generation request.
use super::{BATCH, Engine, Head, LAYERS, TOP, ms};
use anyhow::Result;
use std::time::Instant;

struct Recorded {
    commands: wgpu::CommandBuffer,
    fused: u64,
}

#[derive(Default)]
pub(super) struct Lookahead {
    ready: [Option<Recorded>; BATCH],
    pub hits: u64,
    pub prepared: u64,
    pub prepare_ms: f64,
    #[cfg(test)]
    pub committed: Option<f32>,
}

impl Engine {
    pub(super) fn can_record_ahead(&self, n: usize, routed: usize) -> bool {
        #[cfg(test)]
        if self.graph.disable_lookahead || self.snapshots {
            return false;
        }
        // Only width determines the commands within a request. A greedy
        // singleton updates live state, all other widths use the journal.
        routed == LAYERS
            && n <= BATCH
            && self.graph.verifying == (n > 1)
            && self.graph.group_decode
            && self.graph.tiled
            && self.graph.gpu_argmax
            && !self.profiler.has_gpu_timers()
            && self.layers[0].cache.decoding()
            && self.layers.iter().all(|layer| layer.cache.fits_window(n))
    }

    fn record_target(&mut self, n: usize, bytes: u64) -> Recorded {
        let mut encoder = self.graph.encoder();
        let fused = {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.expand_prompt.run(&mut pass, n, false);
            self.layers
                .iter()
                .map(|l| l.record_direct(&self.graph, &mut pass, n))
                .sum()
        };
        if self.sessions.active.drafting
            && let Some(drafter) = &self.drafter
        {
            drafter.record_context(&mut encoder, n, 0);
        }
        self.head
            .record(&self.graph, &mut encoder, n, n, &mut self.profiler);
        #[cfg(test)]
        if self.graph.inline_commit && n > 1 {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.head
                .accept
                .as_ref()
                .expect("journal verifier")
                .run(&mut pass, 1, false);
            for layer in &self.layers {
                layer.commit(&mut pass, n);
            }
        }
        Recorded {
            commands: self.graph.finish_decode(encoder, bytes),
            fused,
        }
    }

    pub(super) fn forward_recorded(&mut self, n: usize, cache: &mut Lookahead) -> Result<Vec<u32>> {
        let words = n * (1 + LAYERS * TOP);
        #[cfg(test)]
        let words = words + usize::from(self.graph.inline_commit && n > 1);
        let bytes = words * size_of::<f32>();
        let slot = &mut cache.ready[n - 1];
        let record = if let Some(ready) = slot.take() {
            cache.hits += 1;
            ready
        } else {
            self.record_target(n, bytes as u64)
        };
        // The current embeddings, positions, and routing maps were queued
        // before this submit. No token-dependent data is baked into a buffer.
        let start = Instant::now();
        self.graph.queue.submit([record.commands]);
        let stats = &mut self.profiler.stats;
        stats.submit_ms += ms(start);
        stats.fused_dispatches += record.fused;
        stats.saved_compute_passes += (LAYERS * 4 - 1) as u64;
        stats.result_readbacks += 1;
        stats.readback_bytes += bytes as u64;

        // Record only. Wait to submit until the same width actually recurs.
        // No speculative GPU work can advance the cache or recurrent state.
        let start = Instant::now();
        *slot = Some(self.record_target(n, bytes as u64));
        cache.prepare_ms += ms(start);
        cache.prepared += 1;
        let values = self.graph.map_readback(bytes, 0, &mut self.profiler)?;
        let results = values.as_slice();
        #[cfg(test)]
        let results = if self.graph.inline_commit && n > 1 {
            cache.committed = results.last().copied();
            &results[..words - 1]
        } else {
            results
        };
        Head::commit_results(results, n, n, &mut self.layers, &mut self.profiler)
    }
}

#[test]
#[ignore = "requires Qwen4, DFlash 2 and all 40 host-visible GPU banks"]
fn recorded_chat_boundaries() -> Result<()> {
    use super::{CacheLayout, CachePolicy, DEFAULT_DIR, DEFAULT_SLOTS, LoadOptions, SlotCount};
    use std::path::Path;

    // The smallest profiled pool has 44 slots. Four rows fit in one
    // wave on every layer, eight rows require the indirect fallback.
    let mut engine = Engine::load_configured(
        Path::new(DEFAULT_DIR),
        LoadOptions {
            short_windows: true,
            slots: SlotCount::Fixed(DEFAULT_SLOTS),
            cache_layout: CacheLayout::Profiled,
            gpu_layers: LAYERS,
            dflash: true,
            ..Default::default()
        },
    )?
    .engine;
    engine.set_cache_policy(CachePolicy::Adaptive);
    let turns = [
        (
            "user",
            "List the first eight prime numbers in ascending order, separated by commas.",
        ),
        ("assistant", "2, 3, 5, 7, 11, 13, 17, 19"),
        ("user", "Now list the next eight in the same format."),
    ];
    let cancelled = engine.generate_chat(&turns[..1], 40, 0, true, |r, _| r.recorded_ahead == 0)?;
    assert!(cancelled.cancelled && engine.sessions.active.prefix.is_empty());
    assert_eq!(
        (cancelled.prepared_buffers, cancelled.recorded_ahead),
        (2, 1)
    );
    let first = engine.generate_chat(&turns[..1], 40, 3, true, |_, _| true)?;
    assert!(first.recorded_ahead > 0 && first.eos);
    assert_eq!(first.output, turns[1].1);
    let cached = engine.generate_chat(&turns, 40, 7, true, |_, _| true)?;
    assert_eq!(cached.cached, first.prompt_tokens + first.tokens.len());
    assert!(cached.decode_windows[7] > 0);
    assert_eq!(
        cached.prepared_buffers as usize,
        cached.decode_windows[..5].iter().sum::<usize>()
    );

    // Removing a bank must prevent any prepared target work crossing
    // a request boundary. Compare with a fresh greedy continuation.
    engine.set_gpu_layers(LAYERS - 1)?;
    let fresh = engine.generate(&turns, 40, 0, |_, _| true)?;
    assert_eq!((fresh.prepared_buffers, fresh.recorded_ahead), (0, 0));
    assert_eq!((fresh.tokens, fresh.eos), (cached.tokens, cached.eos));
    Ok(())
}
