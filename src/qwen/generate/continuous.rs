//! One model owner, independent recurrent states and a shared paged target.
//! A tick runs bounded prompt work and one target window for ready requests.
use super::*;
#[cfg(test)]
mod gpu_tests;
mod windows;
use crate::qwen::{self as q, Timings, device::IndexWork, draft_vocab::Shortlist};
use windows::{Draft, Policy, split};

pub struct Admission<'a> {
    pub session_id: Option<&'a str>,
    pub messages: &'a [(&'a str, &'a str)],
    pub limit: usize,
    pub draft: DraftMode,
    pub cache_prompt: bool,
    pub cache_policy: q::CachePolicy,
    pub expert_kernel: q::ExpertKernel,
    pub cpu_expert_layers: usize,
    pub draft_vocab: q::DraftVocab,
    pub verify_window: q::VerifyWindow,
    pub profile: bool,
}

pub(crate) struct Turn {
    name: Option<String>,
    retain: bool,
    ids: Vec<u32>,
    limit: usize,
    draft: usize,
    controller: Option<Controller>,
    shortlist: Shortlist,
    candidates: Draft,
    start: Instant,
    decode: Option<Instant>,
    stats: Timings,
    report: Report,
}

impl Turn {
    fn done(&self) -> bool {
        self.report.eos || self.report.tokens.len() >= self.limit
    }
    fn ready(&self) -> bool {
        self.decode.is_some() && !self.done()
    }
    fn width(&self) -> usize {
        if !self.ready() {
            0
        } else {
            (self.draft + 1).min(self.limit - self.report.tokens.len())
        }
    }
    fn compatible(&self, request: &Admission<'_>) -> bool {
        let r = &self.report;
        // A single named chat has only one committed prefix. Uncached
        // anonymous completions have no dependency on each other.
        !(self.name.as_deref() == request.session_id
            && (self.name.is_some() || self.retain || request.cache_prompt))
            && !request.profile
            && r.profile.is_none()
            && request.cpu_expert_layers == 0
            && r.cpu_expert_layers == 0
            && request.cache_policy == r.cache_policy
            && request.expert_kernel == r.expert_kernel
    }
}

#[derive(Default, Clone, Copy)]
struct Window {
    pos: usize,
    offset: usize,
    rows: usize,
    attempted: bool,
    reused: bool,
    accepted: usize,
}

impl Engine {
    /// None means this valid request must wait for another turn to finish.
    /// The reservation includes the worst-case reply, rounded to whole pages.
    pub fn admit(&mut self, a: Admission<'_>) -> Result<Option<usize>> {
        ensure!(
            self.graph.pages.is_some(),
            "admission requires a continuous engine"
        );
        ensure!(
            a.session_id.is_none_or(q::valid_session_id),
            "invalid session_id"
        );
        if self.turns.iter().all(Option::is_some)
            || self.turns.iter().flatten().any(|t| !t.compatible(&a))
        {
            return Ok(None);
        }
        let draft = a.draft.max_tokens(self.drafter.is_some())?;
        let started = Instant::now();
        let ids = self.tokenizer.chat(a.messages)?;
        let prompt = ids.len();
        let context = self.graph.context.tokens;
        ensure!(
            a.limit > 0 && a.limit <= context.saturating_sub(prompt),
            "prompt ({prompt}) and requested answer ({}) must fit the {context}-token context",
            a.limit
        );
        let total = prompt + a.limit;
        let pool = self.graph.pages.as_ref().unwrap();
        if !pool.active_fits(total, |i| self.turns[i].is_some()) {
            return Ok(None);
        }
        // Prefer an exact session, then an empty slot, then the oldest idle
        // prefix. Active slots and their reservations are never evicted.
        let slot = self
            .sessions
            .cursors
            .iter()
            .enumerate()
            .filter(|(i, _)| self.turns[*i].is_none())
            .min_by_key(|(_, c)| {
                let reuse =
                    a.cache_prompt && c.id.as_deref() == a.session_id && !c.prefix.is_empty();
                (!reuse, !c.prefix.is_empty(), c.last_used)
            })
            .unwrap()
            .0;
        self.set_verify_window(a.verify_window)?;
        self.set_draft_vocab(a.draft_vocab)?;
        if self.turns.iter().all(Option::is_none) {
            self.rebudget()?;
            self.set_expert_kernel(a.expert_kernel)?;
            self.set_cpu_expert_layers(a.cpu_expert_layers)?;
            self.set_cache_policy(a.cache_policy);
            self.set_profiling(a.profile);
        }
        let mut profile = self.profiler.begin();
        if let Some(p) = &mut profile {
            p.tokenize_ms = q::ms(started);
        }
        self.activate_slot(slot);
        let pool = self.graph.pages.as_mut().unwrap();
        while !pool.fits(slot, total) {
            let (i, oldest) = self
                .sessions
                .cursors
                .iter_mut()
                .enumerate()
                .filter(|(i, c)| *i != slot && self.turns[*i].is_none() && !c.prefix.is_empty())
                .min_by_key(|(_, c)| c.last_used)
                .expect("idle page reservation");
            oldest.prefix.clear();
            pool.reserve(i, 0);
        }
        let neural = draft > 0 && self.drafter.is_some();
        let name = a.session_id.map(str::to_owned);
        let cursor = &mut self.sessions.cursors[slot];
        if cursor.id != name {
            cursor.prefix.clear();
            cursor.id = name.clone();
        }
        let mut cached = cursor.begin(
            &ids,
            a.cache_prompt,
            neural,
            a.expert_kernel,
            a.cpu_expert_layers,
        );
        pool.reserve(slot, total);
        pool.truncate(slot, cached);
        if let Some(c) = &mut pool.adaptive_rows {
            c.reset_batch();
            pool.target_rows = BATCH;
        }
        let mut cross_session_prefix = false;
        if pool.prefixes.is_some() && a.cache_prompt && a.session_id.is_some() {
            // Only idle named cursors publish checkpoints. Prefer this
            // session on ties. Eviction above may already have removed donors.
            let donor = self
                .sessions
                .cursors
                .iter()
                .enumerate()
                .filter(|(i, c)| {
                    *i != slot
                        && self.turns[*i].is_none()
                        && c.id.is_some()
                        && c.id.as_deref() != a.session_id
                        && c.prefix.len() > cached
                        && c.matches(&ids, neural, a.expert_kernel, a.cpu_expert_layers)
                })
                .max_by_key(|(_, c)| (c.prefix.len(), c.last_used))
                .map(|(i, c)| (i, c.prefix.len()));
            if let Some((from, count)) = donor {
                if let Err(error) = self.copy_prefix(from, slot, count) {
                    self.graph.pages.as_mut().unwrap().reserve(slot, 0);
                    self.trim_empty_pool();
                    return Err(error);
                }
                cached = count;
                cross_session_prefix = true;
                self.sessions.clock += 1;
                self.sessions.cursors[from].last_used = self.sessions.clock;
            }
        }
        self.reset(cached != 0);
        let controller = (a.draft == DraftMode::Auto).then(Controller::default);
        self.turns[slot] = Some(Turn {
            name,
            retain: a.cache_prompt,
            ids,
            limit: a.limit,
            draft,
            shortlist: Shortlist::default(),
            candidates: Draft::default(),
            start: Instant::now(),
            decode: None,
            stats: Default::default(),
            report: Report {
                context_length: context,
                kv_cache: self.graph.kv_cache,
                neural_draft: neural,
                short_windows: self.graph.short_windows(),
                verify_window: a.verify_window,
                draft_vocab: a.draft_vocab,
                auto_draft: controller.as_ref().map(|c| c.stats),
                cached,
                cross_session_prefix,
                profile,
                prompt_tokens: prompt,
                cache_policy: a.cache_policy,
                cache_layout: self.cache_layout,
                cpu_expert_layers: a.cpu_expert_layers,
                prefill_kernel: self.prefill_kernel,
                expert_kernel: a.expert_kernel,
                ..Default::default()
            },
            controller,
        });
        Ok(Some(slot))
    }

    pub fn turn_report(&self, slot: usize) -> Option<&Report> {
        self.turns.get(slot)?.as_ref().map(|t| &t.report)
    }

    pub fn turn_done(&self, slot: usize) -> bool {
        self.turns
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(Turn::done)
    }

    /// Finishing early is cancellation. Never publish partially updated state.
    pub fn finish_turn(&mut self, slot: usize, cancelled: bool) -> Option<Report> {
        let mut t = self.turns.get_mut(slot)?.take()?;
        self.activate_slot(slot);
        t.report.cancelled = cancelled || !t.done();
        if t.retain && !t.report.cancelled {
            if !t.report.eos {
                t.ids.pop();
            }
            self.sessions.clock += 1;
            self.sessions.cursors[slot].last_used = self.sessions.clock;
            self.sessions.cursors[slot].prefix = t.ids;
        }
        self.graph
            .pages
            .as_mut()
            .unwrap()
            .reserve(slot, self.sessions.cursors[slot].prefix.len());
        self.trim_empty_pool();
        Some(t.report)
    }

    /// On a device error the caller must discard all in-flight turns.
    pub fn tick(&mut self) -> Result<()> {
        self.tick_with(Policy::Dynamic)
    }

    fn tick_with(&mut self, policy: Policy) -> Result<()> {
        ensure!(
            self.graph.pages.is_some(),
            "tick requires a continuous engine"
        );
        self.balance_experts()?;
        self.graph.pages.as_mut().unwrap().reset_samples();
        let mut turns = std::mem::take(&mut self.turns);
        let result = self.step_turns(&mut turns, policy);
        self.turns = turns;
        result
    }

    fn step_turns(&mut self, turns: &mut [Option<Turn>], policy: Policy) -> Result<()> {
        let long = turns
            .iter()
            .flatten()
            .any(|t| t.report.prompt_tokens + t.limit >= 2052);
        let live = turns.iter().flatten().count();
        for layer in &mut self.layers {
            layer.select_index_work(if long {
                IndexWork::Select
            } else {
                IndexWork::Keys
            });
        }
        let widths: [usize; BATCH] =
            std::array::from_fn(|i| turns.get(i).and_then(Option::as_ref).map_or(0, Turn::width));
        // Once a sequence is decoding, bound prefill across the whole batch.
        // Rotate the first prompt so a long input cannot starve new arrivals.
        let decoding = widths.iter().any(|n| *n != 0);
        let first = if decoding {
            self.graph.pages.as_ref().unwrap().next_prefill
        } else {
            0
        };
        for i in 0..turns.len() {
            let slot = (first + i) % turns.len();
            let t = &mut turns[slot];
            let Some(t) = t else { continue };
            if t.decode.is_some() {
                continue;
            }
            self.activate_slot(slot);
            for layer in &mut self.layers {
                layer.cache.resume_prefill();
            }
            self.profiler.stats = std::mem::take(&mut t.stats);
            let r = &mut t.report;
            let pos = r.cached + r.processed;
            let n = (r.prompt_tokens - pos).min(if live > 1 {
                self.prefill_batch.min(128)
            } else {
                self.prefill_batch
            });
            let last = pos + n == r.prompt_tokens;
            let prediction =
                self.batch_with_progress(&t.ids, pos, n, usize::from(last), None, |_, _| true)?;
            self.prefill_progress(r, n, t.start);
            r.uploaded_bytes = self.profiler.stats.uploaded_bytes;
            r.misses = self.profiler.stats.gpu_fills + self.profiler.stats.host_fills;
            r.hits = r.processed as u64 * (q::LAYERS * q::TOP) as u64 - r.misses;
            if last {
                let now = Instant::now();
                t.decode = Some(now);
                self.emit_token(r, &mut t.ids, prediction[0], now);
            } else {
                t.stats = std::mem::take(&mut self.profiler.stats);
            }
            if decoding {
                self.graph.pages.as_mut().unwrap().next_prefill = (slot + 1) % turns.len();
                break;
            }
        }
        if decoding {
            self.decode_turns(turns, widths, policy)?;
            // Commit and trim speculative tails before changing any mapping.
            let active = turns.iter().enumerate().fold(0u8, |mask, (i, t)| {
                mask | (u8::from(t.as_ref().is_some_and(|t| !t.done())) << i)
            });
            self.migrate_kv(active)?;
        }
        let pool = self.graph.pages.as_ref().unwrap();
        for (slot, t) in turns.iter_mut().enumerate() {
            if let Some(t) = t {
                t.report.kv_bytes_per_session = self
                    .graph
                    .kv_cache
                    .bytes_for_rows(pool.mapped_rows(slot), self.drafter.is_some());
            }
        }
        Ok(())
    }

    /// Draft only fresh windows. Logical calls keep their own thresholds,
    /// shortlist and counters even when they share one GPU submission.
    fn prepare_drafts(&mut self, turns: &mut [Option<Turn>], caps: [usize; BATCH]) -> Result<()> {
        if !caps.iter().any(|&n| n != 0) {
            return Ok(());
        }
        let capacity = if self.graph.pages.as_ref().unwrap().batch_drafts {
            self.drafter.as_ref().unwrap().capacity(&self.graph)
        } else {
            1
        };
        let mut slots = (0..BATCH).filter(|&slot| caps[slot] != 0);
        while let Some(first) = slots.next() {
            let mut selected = 1u8 << first;
            for slot in slots.by_ref().take(capacity - 1) {
                selected |= 1u8 << slot;
            }
            let count = selected.count_ones() as usize;
            if count == 1 {
                self.activate_slot(first);
            }
            let start = Instant::now();
            let drafter = self.drafter.as_ref().unwrap();
            let mut reduced = [false; BATCH];
            let mut inputs = turns
                .iter_mut()
                .enumerate()
                .filter(|(slot, _)| selected & (1 << slot) != 0)
                .map(|(slot, t)| {
                    let t = t.as_mut().unwrap();
                    reduced[slot] =
                        drafter.use_shortlist(t.report.draft_vocab, &t.ids, t.report.draft_calls);
                    q::draft::DraftInput {
                        slot,
                        committed: &t.ids,
                        shortlist: reduced[slot].then_some(&mut t.shortlist),
                    }
                })
                .collect::<Vec<_>>();
            let pairs = drafter.pair_count(&self.graph, &inputs);
            let blocks =
                drafter.propose_batch(&self.graph, &self.head, &self.weights, &mut inputs)?;
            let share = q::ms(start) / count as f64;
            let pool = self.graph.pages.as_mut().unwrap();
            pool.draft_head_pairs += pairs as u64;
            pool.draft_readback_bytes += (count * drafter.read_words() * 4) as u64;
            if count > 1 {
                pool.draft_batches += 1;
                pool.batched_drafts += count as u64;
            }
            for (slot, block) in (0..BATCH)
                .filter(|slot| selected & (1 << slot) != 0)
                .zip(blocks)
            {
                let t = turns[slot].as_mut().unwrap();
                let r = &mut t.report;
                r.draft_ms += share;
                r.draft_calls += 1;
                r.batched_draft_calls += u64::from(count > 1);
                r.draft_reduced_calls += u64::from(reduced[slot]);
                r.draft_vocab_rows = if reduced[slot] {
                    t.shortlist.len()
                } else {
                    q::device::VOCAB
                };
                t.candidates.ids = r.verification_prefix(&block, caps[slot]);
            }
        }
        Ok(())
    }

    // All journals are complete and disjoint. Submit them together so
    // recovery requires one header write, one pass and no slot switches.
    fn commit_slots(&self, windows: &[Window; BATCH], mask: u8) {
        let lengths = windows.each_ref().map(|w| (1 + w.accepted) as f32);
        self.graph.write(q::device::BATCH_INFO, &lengths);
        let mut encoder = self.graph.encoder();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for layer in &self.layers {
                layer.commit_slots(&mut pass, mask);
            }
        }
        self.graph.queue.submit([encoder.finish()]);
    }

    fn decode_turns(
        &mut self,
        turns: &mut [Option<Turn>],
        mut widths: [usize; BATCH],
        policy: Policy,
    ) -> Result<()> {
        let start = Instant::now();
        let mask = widths
            .iter()
            .enumerate()
            .fold(0u8, |m, (i, &w)| m | ((w > 0) as u8) << i);
        let shared = mask.count_ones() > 1;
        let pool = self.graph.pages.as_mut().unwrap();
        let step = pool.shared_steps;
        if let Some(c) = &mut pool.adaptive_rows {
            let mut remaining = usize::MAX;
            for (slot, width) in widths.iter_mut().enumerate() {
                if *width == 0 {
                    continue;
                }
                let t = turns[slot].as_ref().unwrap();
                remaining = remaining.min(t.limit - t.report.tokens.len());
                // A paused per-request drafter contributes just its anchor.
                // Saved suffixes can be verified without a fresh forward.
                if t.candidates.ids.is_empty()
                    && (t.ids.len() - 1 + BATCH > self.graph.context.tokens
                        || t.controller
                            .as_ref()
                            .is_some_and(|d| !d.should_draft(*width - 1)))
                {
                    *width = 1;
                }
            }
            pool.target_rows = c.choose(&widths, pool.target_capacity, remaining);
        }
        let budget = pool.target_rows;
        let joint_commit = shared && matches!(policy, Policy::Dynamic);
        let mut windows = [Window::default(); BATCH];
        let fixed = split(widths, step, budget);
        let mut caps = [0; BATCH];
        // A draft can be shorter after confidence checks, EOS, or an Auto
        // pause. All proposals must finish before writing target scratch.
        for (slot, &width) in widths.iter().enumerate() {
            if width == 0 {
                continue;
            }
            let t = turns[slot].as_mut().unwrap();
            windows[slot].reused = !t.candidates.ids.is_empty();
            if !joint_commit {
                self.activate_slot(slot);
            }
            let cap = if matches!(policy, Policy::Dynamic) {
                width
            } else {
                fixed[slot]
            };
            let max = cap - 1;
            if windows[slot].reused {
                debug_assert!(t.report.neural_draft && t.candidates.ids.len() <= max);
                windows[slot].attempted = true;
            } else if fixed[slot] > 1
                && t.ids.len() - 1 + BATCH <= self.graph.context.tokens
                && t.controller.as_ref().is_none_or(|c| c.should_draft(max))
            {
                windows[slot].attempted = true;
                if t.report.neural_draft {
                    caps[slot] = max;
                } else {
                    t.candidates.ids = propose(&t.ids, max);
                }
            }
        }
        self.prepare_drafts(turns, caps)?;
        let demand = std::array::from_fn(|slot| {
            if widths[slot] == 0 {
                0
            } else {
                1 + turns[slot].as_ref().unwrap().candidates.ids.len()
            }
        });
        let rows = split::<BATCH>(demand, step, budget);
        let mut owners = [0usize; q::device::TARGET_ROWS];
        let mut total = 0;
        for (slot, w) in windows.iter_mut().enumerate() {
            if rows[slot] == 0 {
                continue;
            }
            let t = turns[slot].as_mut().unwrap();
            w.pos = t.ids.len() - 1;
            w.rows = rows[slot];
            w.offset = total;
            owners[total..total + w.rows].fill(slot);
            total += w.rows;
            if w.reused && w.rows > 1 {
                t.report.reused_draft_steps += 1;
                t.report.reused_draft_tokens += w.rows - 1;
            }
            t.report.borrowed_rows += w.rows.saturating_sub(fixed[slot]);
            t.ids.extend_from_slice(&t.candidates.ids[..w.rows - 1]);
        }
        for layer in &mut self.layers {
            layer.cache.begin_decode();
            if shared {
                layer.cache.filled.fill(false);
            }
        }
        self.profiler.stats = Default::default();
        if self.graph.gpu_argmax {
            self.graph.pages.as_mut().unwrap().sample_decode(
                self.graph.context.gpu_rows / q::context::PAGE,
                windows
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| w.rows != 0)
                    .map(|(slot, w)| (slot, w.offset, w.pos + 1)),
            );
        }
        for (slot, w) in windows.iter().enumerate() {
            if w.rows == 0 {
                continue;
            }
            let t = turns[slot].as_mut().unwrap();
            if let Some(p) = &mut t.report.profile {
                self.profiler.stats = std::mem::take(&mut p.decode);
            }
            self.write_rows(&t.ids, w.pos, w.rows, w.offset, slot)?;
        }
        let verifying = windows.iter().any(|w| w.rows > 1);
        self.graph.active_mask = if shared { mask } else { 0 };
        self.graph.verifying = verifying;
        let result = self.run_batch(&[], 0, total, total, None, &mut |_, _| true);
        self.graph.active_mask = 0;
        self.graph.verifying = false;
        let predictions = result?;
        let mut fills = [0u64; BATCH];
        let mut transferred = [0u64; BATCH];
        if shared {
            let pool = self.graph.pages.as_mut().unwrap();
            pool.shared_steps += 1;
            pool.shared_rows += total as u64;
            pool.peak_rows = pool.peak_rows.max(total);
            pool.wide_steps += u64::from(total > BATCH);
            // An expert loaded for several rows is charged once, to its
            // first use in token order, including multi-wave routing.
            for l in &mut self.layers {
                for (i, &id) in l.latest.iter().enumerate() {
                    if std::mem::take(&mut l.cache.filled[id]) {
                        fills[owners[i / q::TOP]] += 1;
                        transferred[owners[i / q::TOP]] += l.cache.stride as u64;
                    }
                }
            }
            debug_assert_eq!(
                transferred.iter().sum::<u64>(),
                self.profiler.stats.uploaded_bytes
            );
        }
        for (slot, w) in windows.iter_mut().enumerate() {
            if w.rows == 0 {
                continue;
            }
            let t = turns[slot].as_mut().unwrap();
            let verified = &predictions[w.offset..w.offset + w.rows];
            w.accepted = t.ids[w.pos + 1..]
                .iter()
                .zip(verified)
                .take_while(|(a, b)| a == b)
                .count();
            if t.report.neural_draft {
                t.candidates.advance(verified);
            } else {
                t.candidates.ids.clear();
            }
        }
        if verifying && joint_commit {
            self.commit_slots(&windows, mask);
        }
        if let Some(c) = &mut self.graph.pages.as_mut().unwrap().adaptive_rows {
            c.observe(
                total,
                windows.iter().map(|w| w.accepted).sum(),
                q::ms(start),
                transferred.iter().sum::<u64>(),
            );
        }
        for (slot, w) in windows.iter().enumerate() {
            if w.rows == 0 {
                continue;
            }
            let t = turns[slot].as_mut().unwrap();
            let r = &mut t.report;
            let verified = &predictions[w.offset..w.offset + w.rows];
            let accepted = w.accepted;
            r.decode_windows[w.rows - 1] += 1;
            r.accepted += accepted;
            r.proposed += w.rows - 1;
            if verifying {
                if !joint_commit {
                    self.activate_slot(slot);
                    self.commit_recurrent(1 + accepted, w.rows);
                }
                r.state_commits += 1;
                if accepted + 1 < w.rows {
                    t.ids.truncate(w.pos + 1 + accepted);
                    self.graph
                        .pages
                        .as_mut()
                        .unwrap()
                        .truncate(slot, t.ids.len());
                    r.state_repairs += 1;
                }
            }
            if let Some(c) = &mut t.controller {
                if w.attempted {
                    c.observe_draft(q::ms(start), accepted);
                } else {
                    c.observe_greedy(q::ms(start));
                }
                r.auto_draft = Some(c.stats);
            }
            self.emit_token(r, &mut t.ids, verified[accepted], t.decode.unwrap());
            let s = &self.profiler.stats;
            let cumulative = r.profile.is_some();
            let bytes = if shared {
                transferred[slot]
            } else if cumulative {
                s.uploaded_bytes - r.decode_uploaded_bytes
            } else {
                s.uploaded_bytes
            };
            let cpu = if cumulative {
                s.cpu_experts - r.cpu_experts
            } else {
                s.cpu_experts
            };
            let misses = if shared {
                fills[slot] + cpu
            } else if cumulative {
                s.gpu_fills + s.host_fills + s.cpu_experts - r.decode_misses
            } else {
                s.gpu_fills + s.host_fills + cpu
            };
            let hits = (w.rows * q::TOP * q::LAYERS) as u64 - misses;
            r.uploaded_bytes += bytes;
            r.decode_uploaded_bytes += bytes;
            r.decode_misses += misses;
            r.misses += misses;
            r.hits += hits;
            r.decode_hits += hits;
            r.decode_rows += w.rows as u64;
            r.shared_steps += u64::from(shared);
            if let Some(p) = &mut r.profile {
                p.decode = s.clone();
            }
            if cumulative {
                r.cpu_experts = s.cpu_experts;
                r.cpu_expert_ms = s.cpu_expert_ms;
                r.cpu_result_bytes = s.cpu_result_bytes;
                r.decode_route_readbacks = s.route_readbacks;
                r.gpu_verify_batches = s.gpu_verify_batches;
                r.gpu_verify_rows = s.gpu_verify_rows;
                r.fused_dispatches = s.fused_dispatches;
                r.saved_compute_passes = s.saved_compute_passes;
            } else {
                r.cpu_experts += cpu;
                r.cpu_expert_ms += s.cpu_expert_ms;
                r.cpu_result_bytes += s.cpu_result_bytes;
                r.decode_route_readbacks += s.route_readbacks;
                r.gpu_verify_batches += s.gpu_verify_batches;
                if s.gpu_verify_rows > 0 {
                    r.gpu_verify_rows += w.rows as u64;
                }
                r.fused_dispatches += s.fused_dispatches;
                r.saved_compute_passes += s.saved_compute_passes;
            }
        }
        Ok(())
    }
}
