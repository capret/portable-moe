use super::{AutoDraftStats, BATCH, DraftMode, Engine, speculation::Controller};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::time::Instant;

mod continuous;
pub use continuous::Admission;
pub(super) use continuous::Turn;

/// Counts include verification work. An expert needed twice in a
/// single GPU dispatch batch is one upload followed by one hit. Misses
/// include CPU bypasses. Uploaded bytes count only actual weight fills.
#[derive(Default, Serialize, Clone)]
pub struct Report {
    /// Number of target windows executed together with another request.
    pub shared_steps: u64,
    /// Target passes that verified a suffix from an earlier DFlash block.
    pub reused_draft_steps: u64,
    pub reused_draft_tokens: usize,
    /// Extra rows received when a peer proposed fewer guesses than expected.
    pub borrowed_rows: usize,
    pub context_length: usize,
    pub kv_cache: super::KvCache,
    pub kv_bytes_per_session: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<super::Profile>,
    pub prompt_tokens: usize,
    /// Layers scheduled in the current prefill batch, zero between batches.
    pub prefill_layer: usize,
    pub cached: usize,
    /// Reused from a different completed chat, with private state and pages.
    pub cross_session_prefix: bool,
    pub processed: usize,
    pub output: String,
    pub tokens: Vec<u32>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_per_second: f64,
    pub decode_per_second: f64,
    pub cache_policy: super::CachePolicy,
    pub cache_layout: super::CacheLayout,
    pub cpu_expert_layers: usize,
    pub cpu_experts: u64,
    pub cpu_expert_ms: f64,
    pub cpu_result_bytes: u64,
    pub prefill_kernel: super::PrefillKernel,
    pub expert_kernel: super::ExpertKernel,
    /// Top-eight assignments that ran on cooperative matrices during prefill.
    pub expert_matrix_rows: u64,
    pub expert_matrix_tiles: u64,
    /// Pairs of 16-row tiles dispatched together for one expert.
    pub expert_matrix_pairs: u64,
    /// Completed prompt rows that used a 32-row projection tile.
    pub tiled_prompt_tokens: usize,
    /// Prompt tokens processed by the four-row DeltaNet kernel.
    pub delta_prompt_tokens: usize,
    /// Prompt chunks that used the device wave planner on one or more layers.
    pub gpu_prompt_batches: u64,
    pub gpu_prompt_rows: u64,
    pub prefill_route_readbacks: u64,
    pub prefill_readback_bytes: u64,
    pub prefill_gpu_fills: u64,
    /// Cache fills whose down weights shared a dispatch with gate/up.
    pub interleaved_fills: u64,
    pub hits: u64,
    pub misses: u64,
    pub uploaded_bytes: u64,
    /// Excludes prefill. Includes all verification batches.
    pub decode_hits: u64,
    pub decode_misses: u64,
    pub decode_uploaded_bytes: u64,
    /// Multi-row verification batches using at least one GPU-routed layer.
    pub gpu_verify_batches: u64,
    pub gpu_verify_rows: u64,
    /// Target-layer routing readbacks only. Excludes the output readback.
    pub decode_route_readbacks: u64,
    pub proposed: usize,
    pub verify_window: super::VerifyWindow,
    /// DFlash prefixes shortened after applying EOS and request limits.
    pub trimmed_blocks: usize,
    pub skipped_proposals: usize,
    /// All target decode rows, including greedy steps and rejected positions.
    pub decode_rows: u64,
    /// Number of target passes of each width (one through eight rows).
    pub decode_windows: [usize; BATCH],
    /// Dispatches removed by projection/activation and combine/inject fusion during decode.
    pub fused_dispatches: u64,
    /// Compute passes avoided by grouping consecutive direct GPU layers.
    pub saved_compute_passes: u64,
    /// Target steps submitted from a command buffer recorded during a previous step.
    pub recorded_ahead: u64,
    /// Includes buffers prepared but never submitted before the request ended.
    pub prepared_buffers: u64,
    pub prepare_ms: f64,
    pub short_windows: bool,
    pub neural_draft: bool,
    pub draft_vocab: super::DraftVocab,
    pub draft_calls: u64,
    /// Logical draft calls that shared a forward and a readback with other chats.
    pub batched_draft_calls: u64,
    pub draft_reduced_calls: u64,
    /// Distinct head rows per position in the last proposal block.
    pub draft_vocab_rows: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_draft: Option<AutoDraftStats>,
    pub draft_ms: f64,
    /// Verified blocks committed to recurrent state, including partial ones.
    pub state_commits: usize,
    /// Recurrent updates submitted together with target verification.
    #[cfg(test)]
    pub inline_commits: usize,
    /// Subset of blocks with at least one rejected proposal.
    pub state_repairs: usize,
    pub accepted: usize,
    /// Retained for older clients. Neither draft mode replays target layers.
    pub replays: usize,
    pub eos: bool,
    pub cancelled: bool,
}

#[derive(Serialize, Clone)]
pub struct LayerStats {
    pub capacity: usize,
    pub counts: Vec<u64>,
    pub resident: Vec<usize>,
    pub latest: Vec<usize>,
    pub hits: u64,
    pub misses: u64,
    pub cpu_experts: u64,
}

fn end(id: u32) -> bool {
    matches!(id, 248044 | 248046)
}

impl Report {
    fn verification_prefix(&mut self, block: &super::draft::Proposal, max: usize) -> Vec<u32> {
        let available = block.ids[..max]
            .iter()
            .position(|&id| end(id))
            .unwrap_or(max);
        let width = self.verify_window.prefix(&block.confidence[..available]);
        self.trimmed_blocks += usize::from(width < available);
        self.skipped_proposals += available - width;
        block.ids[..width].to_vec()
    }
}

/// Prefer the longest suffix match, breaking ties by recency. Stop at
/// special tokens so no turn separators are proposed as assistant text.
fn propose(ids: &[u32], max: usize) -> Vec<u32> {
    if max == 0 || ids.len() < 2 {
        return vec![];
    }
    for n in (1..=6.min(ids.len() - 1)).rev() {
        let suffix = &ids[ids.len() - n..];
        if let Some(i) = ids[..ids.len() - 1].windows(n).rposition(|w| w == suffix) {
            let draft: Vec<_> = ids[i + n..]
                .iter()
                .copied()
                .take(max)
                .take_while(|&v| v < 248044)
                .collect();
            if !draft.is_empty() {
                return draft;
            }
        }
    }
    vec![]
}

impl Engine {
    fn prefill_progress(&self, report: &mut Report, n: usize, start: Instant) {
        report.prefill_layer = 0;
        report.processed += n;
        // All recurrent layers select the same kernel for this chunk.
        if self.layers[0].uses_prompt_delta(n, self.graph.tiled) {
            report.delta_prompt_tokens += n;
        }
        if self.prefill_kernel != super::PrefillKernel::Standard && n >= super::prefill::MIN_ROWS {
            report.tiled_prompt_tokens += n;
        }
        report.prefill_ms = start.elapsed().as_secs_f64() * 1000.;
        report.prefill_per_second = report.processed as f64 * 1000. / report.prefill_ms;
        let stats = &self.profiler.stats;
        report.gpu_prompt_batches = stats.gpu_prompt_batches;
        report.gpu_prompt_rows = stats.gpu_prompt_rows;
        report.prefill_route_readbacks = stats.route_readbacks;
        report.prefill_readback_bytes = stats.readback_bytes;
        report.prefill_gpu_fills = stats.gpu_fills;
        report.interleaved_fills = stats.interleaved_fills;
        report.expert_matrix_rows = stats.expert_matrix_rows;
        report.expert_matrix_tiles = stats.expert_matrix_tiles;
        report.expert_matrix_pairs = stats.expert_matrix_pairs;
        if let Some(p) = &mut report.profile {
            p.prefill = self.profiler.stats.clone();
        }
    }

    fn emit_token(&self, report: &mut Report, ids: &mut Vec<u32>, next: u32, decode: Instant) {
        let prompt = report.prompt_tokens;
        report.eos = end(next);
        if !report.eos {
            ids.push(next);
        }
        report.tokens = ids[prompt..].to_vec();
        report.output = self.tokenizer.decode(&report.tokens);
        let steps = (report.tokens.len() + usize::from(report.eos)).saturating_sub(1);
        if steps > 0 {
            report.decode_ms = decode.elapsed().as_secs_f64() * 1000.;
            report.decode_per_second = steps as f64 * 1000. / report.decode_ms;
        }
    }
    pub fn layer_stats(&self) -> Vec<LayerStats> {
        self.layers
            .iter()
            .map(|l| LayerStats {
                capacity: l.cache.capacity(),
                counts: l.cache.counts.to_vec(),
                resident: l.cache.resident(),
                latest: l.latest.clone(),
                hits: l.cache.hits,
                misses: l.cache.misses,
                cpu_experts: l.cache.cpu_experts,
            })
            .collect()
    }

    fn sample(&self, r: &mut Report) {
        r.hits = self.layers.iter().map(|l| l.cache.hits).sum();
        r.misses = self.layers.iter().map(|l| l.cache.misses).sum();
        r.cpu_experts = self.profiler.stats.cpu_experts;
        r.cpu_expert_ms = self.profiler.stats.cpu_expert_ms;
        r.cpu_result_bytes = self.profiler.stats.cpu_result_bytes;
        r.uploaded_bytes = self
            .layers
            .iter()
            .map(|l| (l.cache.misses - l.cache.cpu_experts) * l.cache.stride as u64)
            .sum();
    }

    #[cfg(test)]
    fn checkpoint(&self, restore: bool) {
        let mut encoder = self.graph.encoder();
        for layer in &self.layers {
            if let Some(saved) = &layer.snapshot {
                let (src, dst) = if restore {
                    (saved, &layer.state)
                } else {
                    (&layer.state, saved)
                };
                encoder.copy_buffer_to_buffer(src, 0, dst, 0, saved.size());
            }
        }
        self.graph.queue.submit([encoder.finish()]);
    }

    /// Advance the live histories and DeltaNet matrices by the anchor and
    /// accepted prefix only. Attention masks and overwrites discarded KV rows.
    fn commit_recurrent(&self, n: usize, verified: usize) {
        debug_assert!((1..=verified).contains(&n) && verified <= BATCH);
        #[cfg(test)]
        if self.snapshots {
            if n == verified {
                return;
            }
            self.checkpoint(true);
        }
        // A single turn can occupy either physical slot in a paged engine.
        self.graph
            .write(super::device::BATCH_INFO, &[n as f32; BATCH]);
        let mut encoder = self.graph.encoder();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for layer in &self.layers {
                layer.commit(&mut pass, n);
            }
        }
        self.graph.queue.submit([encoder.finish()]);
    }

    /// Return the exact prompt IDs used for generation, including the selected model’s chat template.
    pub fn prompt_ids(&self, messages: &[(&str, &str)]) -> Result<Vec<u32>> {
        self.tokenizer.chat(messages)
    }

    /// Single-sequence greedy generation. Return false from progress to
    /// cancel at a batch boundary. Expert slots stay warm between requests.
    pub fn generate(
        &mut self,
        messages: &[(&str, &str)],
        limit: usize,
        draft: impl Into<DraftMode>,
        progress: impl FnMut(&Report, &Engine) -> bool,
    ) -> Result<Report> {
        self.generate_chat(messages, limit, draft, false, progress)
    }

    /// Use the unnamed session. Recurrent layers cannot rewind to an
    /// arbitrary common prefix, so any edit triggers fresh prefill.
    pub fn generate_chat(
        &mut self,
        messages: &[(&str, &str)],
        limit: usize,
        draft: impl Into<DraftMode>,
        cache_prompt: bool,
        progress: impl FnMut(&Report, &Engine) -> bool,
    ) -> Result<Report> {
        self.generate_chat_in(None, messages, limit, draft, cache_prompt, progress)
    }

    /// Supply the full conversation every turn. An engine loaded with
    /// `load_for_chat` can retain two exact prefixes, including the unnamed
    /// session. A cache miss always falls back to a full prefill.
    pub fn generate_chat_in(
        &mut self,
        session_id: Option<&str>,
        messages: &[(&str, &str)],
        limit: usize,
        draft: impl Into<DraftMode>,
        cache_prompt: bool,
        mut progress: impl FnMut(&Report, &Engine) -> bool,
    ) -> Result<Report> {
        ensure!(
            self.graph.pages.is_none(),
            "use admit and tick for a continuous engine"
        );
        if let Some(id) = session_id {
            ensure!(super::valid_session_id(id), "invalid session_id");
            ensure!(
                self.graph.session_buffers.is_some(),
                "named sessions require Engine::load_for_chat"
            );
        }
        let batch = self.prefill_batch;
        let mode = draft.into();
        let draft = mode.max_tokens(self.drafter.is_some())?;
        let mut controller = (mode == DraftMode::Auto).then(Controller::default);
        let mut profile = self.profiler.begin();
        let start_tokenization = Instant::now();
        let mut ids = self.tokenizer.chat(messages)?;
        if let Some(p) = &mut profile {
            p.tokenize_ms = super::ms(start_tokenization);
        }
        let prompt = ids.len();
        let context = self.graph.context.tokens;
        ensure!(
            limit > 0 && limit <= context.saturating_sub(prompt),
            "prompt ({prompt}) and requested answer ({limit}) must fit the {context}-token context"
        );
        self.rebudget()?;
        let neural_draft = draft > 0 && self.drafter.is_some();
        let mut shortlist = super::draft_vocab::Shortlist::default();
        let cached = self.begin_turn(session_id, &ids, cache_prompt, neural_draft);
        // At 2,052 rows, the 513th complete pool first competes for space.
        // Fix the schedule before recording any reusable decode commands.
        use super::device::IndexWork;
        let work = if prompt + limit >= 2052 {
            IndexWork::Select
        } else if cache_prompt {
            IndexWork::Keys
        } else {
            IndexWork::Off
        };
        for layer in &mut self.layers {
            layer.select_index_work(work);
        }
        let mut report = Report {
            context_length: context,
            kv_cache: self.graph.kv_cache,
            kv_bytes_per_session: self.kv_bytes_per_session(),
            neural_draft,
            short_windows: self.graph.short_windows(),
            verify_window: self.verify_window,
            draft_vocab: self.draft_vocab,
            auto_draft: controller.as_ref().map(|c| c.stats),
            cached,
            profile,
            prompt_tokens: prompt,
            cache_policy: self.layers[0].cache.policy(),
            cache_layout: self.cache_layout,
            cpu_expert_layers: self.cpu_expert_layers,
            prefill_kernel: self.prefill_kernel,
            expert_kernel: self.graph.expert_kernel,
            ..Default::default()
        };
        self.reset(cached != 0);
        let start = Instant::now();
        let mut next = loop {
            let pos = cached + report.processed;
            let n = batch.min(prompt - pos);
            let last = pos + n == prompt;
            let prediction = self.batch_with_progress(
                &ids,
                pos,
                n,
                usize::from(last),
                None,
                |engine, layer| {
                    report.prefill_layer = layer;
                    report.prefill_ms = super::ms(start);
                    engine.sample(&mut report);
                    if let Some(p) = &mut report.profile {
                        p.prefill = engine.profiler.stats.clone();
                    }
                    report.cancelled = !progress(&report, engine);
                    !report.cancelled
                },
            )?;
            if report.cancelled {
                return Ok(report);
            }
            self.prefill_progress(&mut report, n, start);
            if last {
                break prediction[0];
            }
            self.sample(&mut report);
            if !progress(&report, self) {
                report.cancelled = true;
                return Ok(report);
            }
        };

        for layer in &mut self.layers {
            layer.cache.begin_decode();
        }
        self.profiler.stats = Default::default();
        let mut commands = super::recording::Lookahead::default();
        let decode = Instant::now();
        loop {
            report.auto_draft = controller.as_ref().map(|c| c.stats);
            if let Some(p) = &mut report.profile {
                p.decode = self.profiler.stats.clone();
            }
            self.emit_token(&mut report, &mut ids, next, decode);
            self.sample(&mut report);
            report.decode_uploaded_bytes = self.profiler.stats.uploaded_bytes;
            report.gpu_verify_batches = self.profiler.stats.gpu_verify_batches;
            report.gpu_verify_rows = self.profiler.stats.gpu_verify_rows;
            report.decode_rows = self.profiler.stats.tokens;
            report.fused_dispatches = self.profiler.stats.fused_dispatches;
            report.saved_compute_passes = self.profiler.stats.saved_compute_passes;
            report.recorded_ahead = commands.hits;
            report.prepared_buffers = commands.prepared;
            report.prepare_ms = commands.prepare_ms;
            report.decode_route_readbacks = self.profiler.stats.route_readbacks;
            report.decode_misses =
                self.profiler.stats.host_fills + self.profiler.stats.gpu_fills + report.cpu_experts;
            report.decode_hits = self.profiler.stats.tokens * (super::LAYERS * super::TOP) as u64
                - report.decode_misses;
            if !progress(&report, self) {
                report.cancelled = true;
                break;
            }
            if report.eos || report.tokens.len() >= limit {
                break;
            }

            let pos = ids.len() - 1;
            // Leave room for the bonus token, sampled by the last row.
            let max = draft.min(limit - report.tokens.len() - 1);
            let try_draft = max > 0
                && pos + BATCH <= context
                && controller.as_ref().is_none_or(|c| c.should_draft(max));
            // Start after the progress callback. Include proposal, verification
            // and recovery submission without an extra GPU synchronization.
            let step = Instant::now();
            let guesses = if neural_draft {
                if !try_draft {
                    vec![]
                } else {
                    let t = Instant::now();
                    let drafter = self.drafter.as_ref().unwrap();
                    let reduced = drafter.use_shortlist(self.draft_vocab, &ids, report.draft_calls);
                    let proposals = drafter.propose(
                        &self.graph,
                        &self.head,
                        &self.weights,
                        &ids,
                        reduced.then_some(&mut shortlist),
                    )?;
                    report.draft_ms += super::ms(t);
                    report.draft_calls += 1;
                    report.draft_reduced_calls += u64::from(reduced);
                    report.draft_vocab_rows = if reduced {
                        shortlist.len()
                    } else {
                        super::device::VOCAB
                    };
                    report.verification_prefix(&proposals, max)
                }
            } else {
                propose(&ids, max)
            };
            if guesses.is_empty() {
                next =
                    self.batch_with_progress(&ids, pos, 1, 1, Some(&mut commands), |_, _| true)?[0];
                report.decode_windows[0] += 1;
                if let Some(c) = &mut controller {
                    if try_draft {
                        // First-position EOS or an uncertain block. Charge
                        // the neural attempt even when no guesses survived.
                        c.observe_draft(super::ms(step), 0);
                    } else {
                        c.observe_greedy(super::ms(step));
                    }
                }
                continue;
            }
            #[cfg(test)]
            if self.snapshots {
                self.checkpoint(false);
            }
            let n = 1 + guesses.len();
            ids.extend(&guesses);
            self.graph.verifying = true;
            let result =
                self.batch_with_progress(&ids, pos, n, n, Some(&mut commands), |_, _| true);
            self.graph.verifying = false;
            let verified = result?;
            report.decode_windows[n - 1] += 1;
            let accepted = guesses
                .iter()
                .zip(&verified)
                .take_while(|(a, b)| a == b)
                .count();
            report.proposed += guesses.len();
            report.accepted += accepted;
            next = verified[accepted];
            #[cfg(not(test))]
            let committed = false;
            #[cfg(test)]
            let committed = if let Some(keep) = commands.committed.take() {
                ensure!(
                    keep == (1 + accepted) as f32,
                    "GPU verification prefix mismatch"
                );
                report.inline_commits += 1;
                true
            } else {
                false
            };
            if !committed {
                self.commit_recurrent(1 + accepted, n);
            }
            report.state_commits += 1;
            if accepted < guesses.len() {
                ids.truncate(pos + 1 + accepted);
                report.state_repairs += 1;
            }
            if let Some(c) = &mut controller {
                c.observe_draft(super::ms(step), accepted);
            }
        }
        if cache_prompt && !report.cancelled {
            // A token at the output limit has been emitted but not processed.
            if !report.eos {
                ids.pop();
            }
            self.sessions.active.prefix = ids;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_counts_only_eligible_proposals() {
        use crate::qwen::{VerifyWindow, draft::Proposal};
        let mut report = Report {
            verify_window: VerifyWindow::Adaptive,
            ..Default::default()
        };
        let mut block = Proposal {
            ids: [1, 2, 3, 4, 248046, 6, 7],
            confidence: [1., 1., 1., 0.1, 1., 1., 1.],
        };
        assert_eq!(report.verification_prefix(&block, 2), [1, 2]);
        assert_eq!(report.verification_prefix(&block, 7), [1, 2, 3]);
        assert_eq!((report.trimmed_blocks, report.skipped_proposals), (1, 1));
        block.confidence.fill(0.1);
        assert!(report.verification_prefix(&block, 7).is_empty());
        assert_eq!((report.trimmed_blocks, report.skipped_proposals), (2, 5));
        block.ids[0] = 248044;
        assert!(report.verification_prefix(&block, 7).is_empty());
        assert_eq!((report.trimmed_blocks, report.skipped_proposals), (2, 5));
    }

    #[test]
    fn proposals_respect_turns_and_longest_match() {
        assert_eq!(propose(&[1, 2, 3, 4, 2, 5, 1, 2], 2), [3, 4]);
        assert_eq!(propose(&[1, 2, 3, 248046, 1, 2], 4), [3]);
        assert!(propose(&[1, 2, 3], 4).is_empty());
        assert!(propose(&[1, 1], 0).is_empty());
    }
}
