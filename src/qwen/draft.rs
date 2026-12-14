//! Qwen4-35B-A3B DFlash 2, width eight. The draft model only proposes.
//! The target's ordinary verification and rollback determine the output.
#[cfg(test)]
use super::device::storage;
use super::{
    BATCH, Engine,
    device::{BATCH_INFO, Builder, DeviceGraph, Dispatch, SEGMENTS, STREAM, VOCAB},
    draft_vocab::{DraftVocab, ReducedHead, Shortlist},
    gguf::{BF16, Checkpoint},
    layer::Head,
    profile::Profiler,
};
use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors};
use std::{fs, path::Path};
use wgpu::{Buffer, CommandEncoder};

pub const DRAFT_DIR: &str = "artifacts/qwen4-dflash2";
pub(super) const TAPS: [usize; 5] = [19, 23, 27, 31, 35];
const MASK: usize = 248077;
const ANCHOR_BYTES: usize = 16 + 64 * 34;
const _: () = assert!(BATCH * ANCHOR_BYTES <= VOCAB * 4);
pub(super) const WIDTH: usize = 2048;
// A rejected block may write seven positions ahead of the committed prefix.
// Keep that margin outside the drafter's sliding window.
pub(super) const WINDOW: usize = 2048;
pub(super) const KV_ROWS: usize = WINDOW + BATCH;
const RANK: usize = 256;
const CANDIDATES: usize = 16;
pub(super) const PROPOSALS: usize = BATCH - 1;

// The last projection tile reads one padded lane after the last block.
// Devices with only the original single-block workspace keep the solo path.
fn batch_capacity(scratch_rows: usize, slots: usize) -> usize {
    (scratch_rows.saturating_sub(1) / BATCH).clamp(1, slots)
}

const PACKED: usize = PROPOSALS * VOCAB;
const READ_WORDS: usize = PROPOSALS * (RANK + CANDIDATES * 2);
const WALK_WORDS: usize = PROPOSALS * 2;
mod scoring;
pub use scoring::DraftHead;
// Between the result buffer and the inverse expert map in each token's scratch.
pub(super) const CAPTURE: u32 = 107000;
const _: () =
    assert!(super::device::JOBS + super::MAX_PREFILL * super::TOP * 3 <= CAPTURE as usize);
const _: () = assert!(CAPTURE as usize + TAPS.len() * WIDTH <= super::routing::MAP_START);
const _: () = assert!(
    super::device::RESULT + super::device::TARGET_ROWS * (1 + super::LAYERS * super::TOP)
        <= CAPTURE as usize
);
const RESIDUAL: u32 = STREAM as u32;
const NORMAL: u32 = 9000;
const COEFF: u32 = 12000;
const INPUT: u32 = 14336;
const Q: u32 = 17000;
const K: u32 = 20000;
const ATTN: u32 = 22000;
const OUTPUT: u32 = 24576;
pub(super) const MIX: u32 = 25600;
const GATE: u32 = 30000;
const UP: u32 = 37000;
// COEFF doubles as the FC output before each context normalization.
// Every concurrently read projection input must be disjoint from its output.
const _: () = assert!(
    RESIDUAL + 2048 <= NORMAL
        && NORMAL + 2048 <= COEFF
        && COEFF + 2048 <= INPUT
        && INPUT + 2048 <= Q
        && Q + 2048 <= K
        && K + 512 <= ATTN
        && ATTN + 2048 <= OUTPUT
        && OUTPUT + 2048 <= GATE
        && GATE + 6144 <= UP
);

pub(super) struct DFlash {
    context: Vec<Dispatch>,
    block: Vec<Dispatch>,
    pack: Vec<Dispatch>,
    candidates: Vec<Dispatch>,
    reduced: ReducedHead,
    selector: Selector,
    scoring: DraftHead,
    gpu_walk: Option<Dispatch>,
}

// The eighth logit row is unused by the seven proposals. Put the selector
// vectors and final top-16 pairs first, followed by disjoint merge buffers.
pub(super) fn candidate_plan(b: &mut Builder<'_>, shortlist: bool) -> Result<Vec<Dispatch>> {
    let mut width = if shortlist {
        super::draft_vocab::capacity(b.graph.context.tokens)
    } else {
        VOCAB
    };
    let mut free = PACKED + READ_WORDS;
    // 0 and 1 identify full and compact input. Later merge offsets exceed
    // PACKED. Width alone cannot distinguish the two at long contexts.
    let mut src = usize::from(shortlist);
    while width > CANDIDATES {
        let groups = width.div_ceil(256);
        let dst = if groups == 1 {
            PACKED + PROPOSALS * RANK
        } else {
            let start = free;
            free += groups * PROPOSALS * CANDIDATES * 2;
            ensure!(
                free <= BATCH * VOCAB - (PROPOSALS * 2 + 1),
                "draft merge scratch overflow"
            );
            start
        };
        b.dispatch(
            "draft_candidates",
            groups,
            None,
            [src as u32, dst as u32, width as u32, groups as u32],
        );
        width = groups * CANDIDATES;
        src = dst;
    }
    Ok(std::mem::take(&mut b.ops))
}
struct Selector {
    previous: Vec<u16>,
    next: Vec<u16>,
}

pub(super) struct DraftInput<'a> {
    pub slot: usize,
    pub committed: &'a [u32],
    pub shortlist: Option<&'a mut Shortlist>,
}

pub(super) struct Proposal {
    pub ids: [u32; PROPOSALS],
    /// Relative mass of the winning adjusted logit within this position's
    /// 16 candidates. This is a scheduling hint, never a target probability.
    pub confidence: [f32; PROPOSALS],
}

fn validate_config(config: &serde_json::Value) -> Result<()> {
    use serde_json::json;
    let d = &config["dflash_config"];
    ensure!(
        config["architectures"] == json!(["DFlash2DraftModel"])
            && config["hidden_size"] == WIDTH
            && config["vocab_size"] == VOCAB
            && config["num_hidden_layers"] == TAPS.len()
            && config["head_dim"] == 128
            && config["num_attention_heads"] == 16
            && config["num_key_value_heads"] == 2
            && config["intermediate_size"] == 6144
            && config["sliding_window"] == WINDOW
            && config["rope_theta"] == 10000000
            && config["is_neox_style"] == true
            && config["is_causal"] == true
            && config["rms_norm_eps"] == json!(1e-6)
            && d["target_layer_ids"] == json!(TAPS)
            && d["mask_token_id"] == MASK
            && d["block_size"] == BATCH
            && d["conv_group_size"] == 16
            && d["conv_kernel_size"] == 2
            && d["selector_rank"] == RANK
            && d["selector_top_k"] == CANDIDATES,
        "expected the five-layer Qwen4-35B-A3B DFlash 2 configuration"
    );
    Ok(())
}

fn read<'a>(model: &SafeTensors<'a>, key: &str, shape: &[usize]) -> Result<&'a [u8]> {
    let data = model
        .tensor(key)
        .with_context(|| format!("missing draft tensor {key}"))?;
    ensure!(
        data.dtype() == Dtype::BF16 && data.shape() == shape,
        "invalid draft tensor {key}"
    );
    Ok(data.data())
}
fn bf(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}
fn half_words(bytes: &[u8]) -> impl Iterator<Item = u16> + '_ {
    bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
}

struct Plan<'a, 'm> {
    b: Builder<'a>,
    model: &'a SafeTensors<'m>,
}
impl Plan<'_, '_> {
    fn weight(&self, key: &str, shape: &[usize]) -> Result<Buffer> {
        let key = format!("{}{key}", self.b.prefix);
        Ok(self.b.graph.upload(&key, read(self.model, &key, shape)?))
    }
    fn linear(&mut self, key: &str, rows: usize, cols: usize, src: u32, dst: u32) -> Result<()> {
        let w = self.weight(&format!("{key}.weight"), &[rows, cols])?;
        self.b
            .dispatch("project", rows, Some(&w), [src, dst, cols as u32, BF16]);
        Ok(())
    }
    fn norm(&mut self, key: &str, src: u32, dst: u32) -> Result<()> {
        let key = format!("{}{key}.weight", self.b.prefix);
        let values: Vec<_> = half_words(read(self.model, &key, &[WIDTH])?)
            .map(bf)
            .collect();
        let w = self.b.graph.upload(&key, bytemuck::cast_slice(&values));
        self.b
            .dispatch("norm", 1, Some(&w), [src, dst, WIDTH as u32, 0]);
        Ok(())
    }
    fn rope(&mut self, query: bool, segmented: bool) -> Result<()> {
        let (key, src, heads) = if query { ("q", Q, 16) } else { ("k", K, 2) };
        let w = self.weight(&format!("self_attn.{key}_norm.weight"), &[128])?;
        self.b.dispatch(
            "draft_rope",
            heads,
            Some(&w),
            [src, u32::from(segmented), 0, 0],
        );
        Ok(())
    }
    fn conv(&mut self, kind: &str, output: bool) -> Result<()> {
        let base = self.weight(&format!("{kind}_conv.base_kernel"), &[2, 2, WIDTH])?;
        let config = if output {
            [OUTPUT, RESIDUAL, 1, 0]
        } else {
            self.linear(
                &format!("{kind}_conv.kernel_projection"),
                512,
                WIDTH,
                NORMAL,
                COEFF,
            )?;
            [NORMAL, INPUT, 0, 0]
        };
        self.b.dispatch("draft_conv", 32, Some(&base), config);
        Ok(())
    }
    fn layer(&mut self, context: &mut Vec<Dispatch>, block: &mut Vec<Dispatch>) -> Result<()> {
        // K/V projections are shared between target-context ingestion and
        // the eight speculative rows. Both bind this draft layer's own cache.
        self.linear("self_attn.k_proj", 256, WIDTH, INPUT, K)?;
        self.linear("self_attn.v_proj", 256, WIDTH, INPUT, K + 256)?;
        let kv = std::mem::take(&mut self.b.ops);
        context.extend(kv.iter().cloned());
        self.rope(false, false)?;
        context.append(&mut self.b.ops);
        self.norm("input_layernorm", RESIDUAL, NORMAL)?;
        self.conv("attention", false)?;
        self.linear("self_attn.q_proj", WIDTH, WIDTH, INPUT, Q)?;
        self.rope(true, true)?;
        // Dispatch objects clone handles, never the weight buffers.
        self.b.ops.extend(kv);
        self.rope(false, true)?;
        self.b.op("draft_attention", 16);
        self.linear("self_attn.o_proj", WIDTH, WIDTH, ATTN, OUTPUT)?;
        self.conv("attention", true)?;
        self.norm("post_attention_layernorm", RESIDUAL, NORMAL)?;
        self.conv("mlp", false)?;
        self.linear("mlp.gate_proj", 6144, WIDTH, INPUT, GATE)?;
        self.linear("mlp.up_proj", 6144, WIDTH, INPUT, UP)?;
        self.b.dispatch("draft_silu", 96, None, [GATE, UP, 0, 0]);
        self.linear("mlp.down_proj", WIDTH, 6144, GATE, OUTPUT)?;
        self.conv("mlp", true)?;
        block.append(&mut self.b.ops);
        Ok(())
    }
}

impl Engine {
    /// Load the optional, local BF16 drafter. Request a positive draft
    /// length to use it. Zero keeps ordinary greedy decoding.
    pub fn enable_dflash(&mut self, dir: &Path) -> Result<()> {
        anyhow::ensure!(
            self.model().supports_dflash(),
            "this DFlash checkpoint requires Qwen4-35B-A3B"
        );
        ensure!(self.drafter.is_none(), "DFlash 2 already loaded");
        let config = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
        validate_config(&config)?;
        let file =
            fs::File::open(dir.join("model.safetensors")).context("opening DFlash 2 checkpoint")?;
        // SAFETY: like the GGUF shards, the draft checkpoint must stay
        // immutable while loading. All tensors are copied before this returns.
        let map = unsafe { memmap2::Mmap::map(&file) }.context("mapping DFlash 2 checkpoint")?;
        let model = SafeTensors::deserialize(&map)?;
        ensure!(model.len() == 81, "unexpected Qwen4 DFlash 2 tensor count");
        let selector = Selector {
            previous: half_words(read(
                &model,
                "candidate_selector.predecessor_codebook",
                &[VOCAB, RANK],
            )?)
            .collect(),
            next: half_words(read(
                &model,
                "candidate_selector.successor_codebook",
                &[VOCAB, RANK],
            )?)
            .collect(),
        };
        let draft_bytes = self.graph.kv_cache.draft_bytes();
        let states = (0..TAPS.len())
            .map(|_| self.graph.session_storage("draft KV", draft_bytes))
            .collect::<Result<Vec<_>>>()?;
        let graph = &self.graph;
        let make = |state, prefix| Plan {
            model: &model,
            b: Builder {
                graph,
                checkpoint: &self.weights,
                state,
                prefix,
                ops: vec![],
            },
        };
        let mut p = make(&states[0], String::new());
        p.linear("fc", WIDTH, TAPS.len() * WIDTH, CAPTURE, COEFF)?;
        p.norm("hidden_norm", COEFF, INPUT)?;
        let mut context = std::mem::take(&mut p.b.ops);
        let mut block = vec![];
        for (i, state) in states.iter().enumerate() {
            make(state, format!("layers.{i}.")).layer(&mut context, &mut block)?;
            graph.queue.submit([]);
            graph.device.poll(wgpu::PollType::wait_indefinitely())?;
        }
        p.norm("norm", RESIDUAL, MIX)?;
        p.linear(
            "candidate_selector.hidden_projection",
            RANK,
            WIDTH,
            MIX,
            GATE,
        )?;
        block.append(&mut p.b.ops);
        for i in 0..graph.context.running_slots.clamp(1, BATCH) {
            p.b.dispatch("draft_pack", 4, None, [GATE, (i * BATCH) as u32, 0, 0]);
        }
        let pack = std::mem::take(&mut p.b.ops);
        let candidates = candidate_plan(&mut p.b, false)?;
        let reduced = ReducedHead::new(graph, &self.weights, &self.head)?;
        let mask = graph.upload(
            "DFlash mask",
            bytemuck::cast_slice(&self.weights.embedding(MASK)?),
        );
        p.b.dispatch(
            "expand_draft",
            8,
            Some(&mask),
            [(ANCHOR_BYTES / 4) as u32, 0, 0, 0],
        );
        block.insert(0, p.b.ops.pop().unwrap());
        for (i, &layer) in TAPS.iter().enumerate() {
            self.layers[layer + 1].capture(graph, &self.weights, CAPTURE + (i * WIDTH) as u32);
        }
        self.sessions.clear();
        self.drafter = Some(DFlash {
            context,
            block,
            pack,
            candidates,
            reduced,
            selector,
            scoring: DraftHead::Separate,
            gpu_walk: None,
        });
        Ok(())
    }
}

fn append_anchor(
    data: &mut Vec<u8>,
    weights: &Checkpoint,
    anchor: u32,
    pos: usize,
    slot: usize,
) -> Result<()> {
    let header = [pos as f32, slot as f32, anchor as f32, 0.];
    data.extend_from_slice(bytemuck::bytes_of(&header));
    data.extend_from_slice(weights.token_block(anchor as usize)?);
    Ok(())
}

impl DFlash {
    pub(super) fn switch_session(&mut self, slot: usize) {
        for op in self.context.iter_mut().chain(&mut self.block) {
            op.switch_session(slot);
        }
    }

    #[cfg(test)]
    pub(super) fn select_window(&mut self, graph: &DeviceGraph, project: bool) {
        for op in self.context.iter_mut().chain(&mut self.block) {
            op.select_window(graph, project, false);
        }
    }
    pub fn use_shortlist(&self, mode: DraftVocab, committed: &[u32], calls: u64) -> bool {
        mode.use_shortlist(&self.reduced.base, committed, calls)
    }

    pub fn record_context(&self, encoder: &mut CommandEncoder, n: usize, mask: u8) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for op in &self.context {
            if mask != 0 {
                op.run_multi(&mut pass, n, true, mask);
            } else {
                op.run(&mut pass, n, true);
            }
        }
    }

    pub fn propose(
        &self,
        graph: &DeviceGraph,
        head: &Head,
        weights: &Checkpoint,
        committed: &[u32],
        shortlist: Option<&mut Shortlist>,
    ) -> Result<Proposal> {
        let mut input = [DraftInput {
            slot: graph.slot,
            committed,
            shortlist,
        }];
        Ok(self
            .propose_batch(graph, head, weights, &mut input)?
            .remove(0))
    }

    /// Reuse the existing prompt workspace without enlarging the KV pool.
    pub fn capacity(&self, graph: &DeviceGraph) -> usize {
        batch_capacity(graph.prefill_limit, self.pack.len())
    }

    pub fn propose_batch(
        &self,
        graph: &DeviceGraph,
        head: &Head,
        weights: &Checkpoint,
        inputs: &mut [DraftInput<'_>],
    ) -> Result<Vec<Proposal>> {
        let count = inputs.len();
        ensure!((1..=self.capacity(graph)).contains(&count));
        ensure!(count == 1 || graph.pages.is_some());
        let mut mask = 0u8;
        let n = count * BATCH;
        let mut anchors = Vec::with_capacity(count * ANCHOR_BYTES);
        graph.write(BATCH_INFO, &[n as f32, 1.0]);
        for (i, input) in inputs.iter().enumerate() {
            let anchor = *input.committed.last().context("missing DFlash anchor")?;
            let pos = input.committed.len() - 1;
            let slot = input.slot;
            ensure!(pos + BATCH <= graph.context.tokens && (anchor as usize) < VOCAB);
            ensure!(slot < BATCH && mask & (1 << slot) == 0);
            if count == 1 {
                ensure!(slot == graph.slot);
            }
            mask |= 1 << slot;
            append_anchor(&mut anchors, weights, anchor, pos, slot)?;
            if graph.pages.is_some() {
                graph.write(SEGMENTS + 2 * slot, &[(i * BATCH) as f32, BATCH as f32]);
            }
        }
        graph
            .queue
            .write_buffer(&graph.scratch, (graph.logits * 4) as u64, &anchors);
        let mut encoder = graph.encoder();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for op in &self.block {
                if count > 1 && matches!(op.name, "draft_rope" | "draft_attention") {
                    op.run_multi(&mut pass, BATCH, true, mask);
                } else {
                    op.run(&mut pass, n, true);
                }
            }
        }
        self.score(graph, head, encoder, inputs)
    }
}

#[cfg(test)]
fn top16(scores: &[f32]) -> Result<[usize; CANDIDATES]> {
    let mut best = [0; CANDIDATES];
    let mut values = [f32::NEG_INFINITY; CANDIDATES];
    for (i, &score) in scores.iter().enumerate() {
        ensure!(score.is_finite(), "nonfinite draft logits");
        if score <= values[CANDIDATES - 1] {
            continue;
        }
        let rank = values.partition_point(|v| *v >= score);
        values[rank..].rotate_right(1);
        best[rank..].rotate_right(1);
        values[rank] = score;
        best[rank] = i;
    }
    Ok(best)
}

impl Selector {
    fn walk(&self, data: &[f32], anchor: u32) -> Result<Proposal> {
        ensure!(data.len() == READ_WORDS, "incomplete draft readback");
        let (hidden, pairs) = data.split_at(PROPOSALS * RANK);
        let mut prev = anchor as usize;
        let mut proposal = Proposal {
            ids: [0; PROPOSALS],
            confidence: [0.; PROPOSALS],
        };
        for (position, (candidates, h)) in pairs
            .chunks_exact(CANDIDATES * 2)
            .zip(hidden.chunks_exact(RANK))
            .enumerate()
        {
            let mut peak = f32::NEG_INFINITY;
            let mut winner = 0;
            let mut scores = [0.; CANDIDATES];
            for (pair, slot) in candidates.chunks_exact(2).zip(&mut scores) {
                let idx = pair[1] as usize;
                ensure!(idx < VOCAB && idx as f32 == pair[1], "invalid draft token");
                let mut score = pair[0];
                for (j, &value) in h.iter().enumerate() {
                    score +=
                        value * bf(self.previous[prev * RANK + j]) * bf(self.next[idx * RANK + j]);
                }
                ensure!(score.is_finite(), "nonfinite draft selector score");
                *slot = score;
                if score > peak {
                    peak = score;
                    winner = idx;
                }
            }
            prev = winner;
            proposal.ids[position] = winner as u32;
            proposal.confidence[position] =
                scores.iter().map(|s| (s - peak).exp()).sum::<f32>().recip();
        }
        Ok(proposal)
    }
}

#[test]
fn batch_capacity_respects_scratch_and_slot_limits() {
    assert_eq!(batch_capacity(8, 8), 1);
    assert_eq!(batch_capacity(16, 8), 1);
    assert_eq!(batch_capacity(20, 8), 2);
    assert_eq!(batch_capacity(64, 8), 7);
    assert_eq!(batch_capacity(128, 3), 3);
    assert_eq!(batch_capacity(128, 8), 8);
}

#[test]
fn selector_confidence_preserves_winners_and_ties() -> Result<()> {
    let selector = Selector {
        previous: vec![0; CANDIDATES * RANK],
        next: vec![0; CANDIDATES * RANK],
    };
    let mut data = vec![0.; READ_WORDS];
    for (i, pair) in data[PROPOSALS * RANK..].chunks_exact_mut(2).enumerate() {
        pair[1] = (i % CANDIDATES) as f32;
    }
    // Equal scores keep the first ID. A large logit must not overflow
    // softmax, and the raw selector choice is still used at every step.
    data[PROPOSALS * RANK + 2 * (CANDIDATES + 5)] = 1000.;
    let block = selector.walk(&data, 0)?;
    assert_eq!(block.ids, [0, 5, 0, 0, 0, 0, 0]);
    assert_eq!(block.confidence[0], 1. / CANDIDATES as f32);
    assert_eq!(block.confidence[1], 1.);
    data[PROPOSALS * RANK] = f32::NAN;
    assert!(selector.walk(&data, 0).is_err());
    Ok(())
}

#[test]
fn selector_ties_and_nonfinite() {
    let mut v = vec![0.; 32];
    v[31] = 1.;
    let best = top16(&v).unwrap();
    assert_eq!(best[0], 31);
    assert_eq!(best[15], 14);
    v[22] = f32::NAN;
    assert!(top16(&v).is_err());
}

#[test]
#[ignore = "requires Vulkan and the local Qwen4 GGUF"]
fn reduced_draft_head_matches_full_projection() -> Result<()> {
    use super::{CONTEXT, device::VOCAB, draft_vocab::CAPACITY};
    let graph = DeviceGraph::new(crate::gpu::Gpu::open());
    let weights = Checkpoint::open(Path::new(super::DEFAULT_DIR))?;
    let state = storage(&graph.device, "projection test state", 4);
    let head = Head::load(&graph, &weights, &state)?;
    let reduced = ReducedHead::new(&graph, &weights, &head)?;
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    graph.write(BATCH_INFO, &[BATCH as f32, 1.]);
    for row in 1..BATCH {
        let input = (0..WIDTH)
            .map(|i| {
                if row == 1 {
                    0.
                } else {
                    ((i * row) as f32 * 0.132).sin()
                }
            })
            .collect::<Vec<_>>();
        graph.write(row * super::device::STRIDE + MIX as usize, &input);
    }
    let mut encoder = graph.encoder();
    head.score_draft(&mut encoder.begin_compute_pass(&Default::default()));
    let full = graph.read(encoder, graph.logits, 1, PACKED, 1, &mut profiler)?;
    // Start with a large list, then shrink it. Poison the entire unused
    // tail so that stale logits, including NaNs, cannot pass unnoticed.
    for committed in [
        (0..CONTEXT as u32)
            .map(|i| i * 119 % VOCAB as u32)
            .collect::<Vec<_>>(),
        vec![10, 32767, 32768, 65535, 65536, VOCAB as u32 - 1],
        vec![0],
    ] {
        let mut list = Shortlist::default();
        reduced.prepare(&graph, &mut list, &committed)?;
        graph.write(graph.logits, &vec![f32::NAN; PROPOSALS * CAPACITY]);
        let mut encoder = graph.encoder();
        reduced.score(&mut encoder.begin_compute_pass(&Default::default()), &list);
        let results = graph.read(
            encoder,
            graph.logits,
            1,
            PACKED + READ_WORDS,
            1,
            &mut profiler,
        )?;
        let pairs = &results[PACKED + PROPOSALS * RANK..];
        for row in 0..PROPOSALS {
            let expected = list
                .tokens()
                .iter()
                .map(|&token| full[row * VOCAB + token as usize])
                .collect::<Vec<_>>();
            let actual = &results[row * CAPACITY..(row + 1) * CAPACITY];
            assert!(actual[list.len()..].iter().all(|x| x.is_nan()));
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a, b, "row {row} compact {i} original {}", list.tokens()[i]);
            }
            for (rank, idx) in top16(&expected)?.into_iter().enumerate() {
                let p = (row * CANDIDATES + rank) * 2;
                assert_eq!(
                    &pairs[p..p + 2],
                    &[expected[idx], list.tokens()[idx] as f32]
                );
            }
        }
        eprintln!(
            "verified {} compact rows x {PROPOSALS} positions",
            list.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan and the local Qwen4 GGUF"]
fn gpu_draft_candidates() -> Result<()> {
    let graph = DeviceGraph::new(crate::gpu::Gpu::open());
    let weights = Checkpoint::open(Path::new(super::DEFAULT_DIR))?;
    let state = storage(&graph.device, "selector test", 4);
    let ops = candidate_plan(
        &mut Builder {
            graph: &graph,
            checkpoint: &weights,
            state: &state,
            prefix: String::new(),
            ops: vec![],
        },
        false,
    )?;
    let mut scores = vec![0.; PACKED];
    for (i, row) in scores.chunks_exact_mut(VOCAB).enumerate() {
        for (token, value) in row.iter_mut().enumerate() {
            *value = match i {
                0 => {
                    if token % 2 == 0 {
                        -0.0
                    } else {
                        0.0
                    }
                }
                1 => token as f32,
                2 => -(token as f32),
                3 => (token % 257) as f32,
                _ => ((token * (2137 + i) + i) % 91739) as f32 - 51234.,
            };
        }
    }
    let select = |input: &[f32]| -> Result<Vec<f32>> {
        graph.write(graph.logits, input);
        let mut encoder = graph.encoder();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for op in &ops {
                op.run(&mut pass, PROPOSALS, false);
            }
        }
        let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
        graph.read(
            encoder,
            graph.logits + PACKED + PROPOSALS * RANK,
            1,
            PROPOSALS * CANDIDATES * 2,
            1,
            &mut profiler,
        )
    };
    let pairs = select(&scores)?;
    for (row, result) in scores
        .chunks_exact(VOCAB)
        .zip(pairs.chunks_exact(2 * CANDIDATES))
    {
        for (token, pair) in top16(row)?.into_iter().zip(result.chunks_exact(2)) {
            assert_eq!(pair, [row[token], token as f32]);
        }
    }
    scores[VOCAB - 1] = f32::NAN;
    scores[VOCAB] = f32::NEG_INFINITY;
    let invalid = select(&scores)?;
    assert!(!invalid[0].is_finite() && !invalid[2 * CANDIDATES].is_finite());
    Ok(())
}

#[test]
#[ignore = "requires Qwen4 GGUF and Vulkan"]
fn packed_draft_matches_cpu() -> Result<()> {
    use super::device::{POSITION, STRIDE, storage};
    let graph = DeviceGraph::new(crate::gpu::Gpu::open());
    let weights = Checkpoint::open(Path::new(super::DEFAULT_DIR))?;
    let state = storage(&graph.device, "unused", 16);
    let mut b = Builder {
        graph: &graph,
        checkpoint: &weights,
        state: &state,
        prefix: String::new(),
        ops: vec![],
    };
    let mask = weights.embedding(MASK)?;
    let buffer = graph.upload("mask", bytemuck::cast_slice(&mask));
    b.dispatch(
        "expand_draft",
        8,
        Some(&buffer),
        [(ANCHOR_BYTES / 4) as u32, 0, 0, 0],
    );
    let cases = [(248044, 131075, 4), (53, 19, 1)];
    let mut packed = Vec::new();
    for (id, pos, slot) in cases {
        append_anchor(&mut packed, &weights, id, pos, slot)?;
    }
    assert_eq!(packed.len(), ANCHOR_BYTES * cases.len());
    graph
        .queue
        .write_buffer(&graph.scratch, (graph.logits * 4) as u64, &packed);
    let n = cases.len() * BATCH;
    let mut encoder = graph.encoder();
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        b.ops[0].run(&mut pass, n, false);
    }
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let input = graph.read(encoder, STREAM, STRIDE, WIDTH, n, &mut profiler)?;
    let header = graph.read(graph.encoder(), POSITION, STRIDE, 3, n, &mut profiler)?;
    for (i, (id, pos, slot)) in cases.into_iter().enumerate() {
        let token = weights.embedding(id as usize)?;
        for t in 0..BATCH {
            let row = i * BATCH + t;
            assert_eq!(
                &header[3 * row..][..3],
                &[(pos + t) as f32, slot as f32, id as f32]
            );
            let expected = if t == 0 { &token } else { &mask };
            assert_eq!(&input[row * WIDTH..][..WIDTH], expected);
        }
    }
    Ok(())
}
