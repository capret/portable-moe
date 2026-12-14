use super::profile::{Profiler, Stage, ms};
use super::{
    cache::{Cache, EXPERTS, TOP, route},
    cpu::{CpuExperts, WIDTH},
    device::*,
    gguf::*,
    routing::{self, Router},
};
use anyhow::{Context, Result};
use std::time::Instant;
use wgpu::{Buffer, CommandEncoder, ComputePass};

#[cfg(test)]
mod timeline;

const NORM: u32 = 8704;
const LOW: u32 = 16896;
const GATES: u32 = 17156;
const MIX: u32 = 25600;
const BLOCK: u32 = 27648;
const QKV: u32 = 30000;
const BA: u32 = 42288;
const ATTN: u32 = 43008;
const KEY: u32 = 51200;
// Keep in sync with the per-rank output region in kernels/common.wgsl.
const PARTS: usize = 64096;
const SHARED_GATE: u32 = 81000;
const SHARED_MIX: u32 = 82024;
const SHARED_OUT: u32 = 82536;
#[cfg(test)]
const SHARED_SCALE: u32 = 84584;

// In sync with kernels/recovery.wgsl. PLE exists only in layer one.
pub(super) const LIVE_WORDS: usize = 98_304 + 32 * 128 * 128;
pub(super) const fn journal_words(ple: bool) -> usize {
    BATCH * (8192 + 2048 + 4096 + 64 + if ple { 8192 } else { 0 })
}
pub(super) const fn commit_groups(ple: bool) -> usize {
    (32 * 128 * 128 + 8192 + if ple { 8192 } else { 0 }) / 128
}

pub(super) enum Routing<'a> {
    Gpu,
    Host,
    Hybrid(&'a CpuExperts),
}

pub(super) struct Layer {
    gather: Dispatch,
    before: Vec<Dispatch>,
    recovery: Option<Recovery>,
    mixer_range: std::ops::Range<usize>,
    recurrent_projection: Option<Dispatch>,
    after: Vec<Dispatch>,
    compact: Option<Compact>,
    decode_experts: Option<[Dispatch; 2]>,
    pub state: Buffer,
    #[cfg(test)]
    pub snapshot: Option<Buffer>,
    #[cfg(test)]
    alternate: Option<Recovery>,
    pub pool: Buffer,
    pub router: Option<Router>,
    pub cache: Cache,
    pub stream: super::tiers::StreamCache,
    pub latest: Vec<usize>,
    pub(super) index: usize,
}

struct Compact {
    before: Vec<Dispatch>,
    verify: Option<Vec<Dispatch>>,
    mixer: std::ops::Range<usize>,
    shared: Vec<Dispatch>,
    saved: u64,
}

impl Compact {
    fn before(&self, verifying: bool) -> &[Dispatch] {
        if verifying && let Some(ops) = &self.verify {
            ops
        } else {
            &self.before
        }
    }
}

impl Builder<'_> {
    fn norm(&mut self, name: &str, src: u32, dst: u32) -> Result<()> {
        let scale = self.tensor(&format!("{name}.weight"), &[8192], F32)?;
        self.dispatch("norm", 4, Some(&scale), [src, dst, 2048, 0]);
        Ok(())
    }
    fn read_stream(&mut self, norm: &str, hyper: &str, kind: u32) -> Result<()> {
        if self.checkpoint.model.profile().hyper_connections {
            self.hyper(hyper, kind)
        } else {
            let scale = self.tensor(norm, &[2048], F32)?;
            self.dispatch("norm", 1, Some(&scale), [STREAM as u32, MIX, 2048, 0]);
            Ok(())
        }
    }
    fn write_stream(&mut self) {
        if self.checkpoint.model.profile().hyper_connections {
            self.op("inject", 128);
        } else {
            self.op("residual", 32);
        }
    }
    fn hyper(&mut self, stage: &str, kind: u32) -> Result<()> {
        self.norm(&format!("{stage}_norm"), STREAM as u32, NORM)?;
        if stage == "output_hc" {
            self.matrix("output_hc_down", kind, 8192, 256, NORM, LOW)?;
        } else {
            self.matrix(&format!("{stage}_down_inject"), kind, 8192, 260, NORM, LOW)?;
        }
        self.op("compress", 4);
        self.matrix(&format!("{stage}_up"), kind, 256, 8192, LOW, GATES)?;
        self.op("mix_streams", 32);
        Ok(())
    }
    fn ple(&mut self) -> Result<()> {
        self.matrix("ple_key", Q8, 2048, 8192, PLE as u32, KEY)?;
        self.matrix("ple_value", Q8, 2048, 2048, PLE as u32, BLOCK)?;
        self.norm("ple_norm_query", STREAM as u32, NORM)?;
        self.norm("ple_norm_key", KEY, KEY)?;
        self.op("ple_gate", 4);
        self.norm("ple_norm_conv", KEY, NORM)?;
        let conv = self.tensor("ple_conv1d.weight", &[4, 8192], BF16)?;
        self.dispatch("ple_conv", 128, Some(&conv), [0; 4]);
        Ok(())
    }
    fn recurrent_projections(&mut self) -> Result<Option<Dispatch>> {
        if self.checkpoint.model.profile().split_recurrent {
            self.stacked_q8(QKV, &[("attn_qkv", 8192), ("attn_gate", 4096)])?;
            self.matrix("ssm_beta", F32, 2048, 32, MIX, BA)?;
            self.matrix("ssm_alpha", F32, 2048, 32, MIX, BA + 32)?;
            return Ok(None);
        }
        let qkv = self.tensor("attn_qkv_gate.weight", &[2048, 12288], Q8)?;
        let rates = self.checkpoint.data(
            &format!("{}ssm_beta_alpha.weight", self.prefix),
            &[2048, 64],
            BF16,
        )?;
        let dt = self
            .checkpoint
            .data(&format!("{}ssm_dt.bias", self.prefix), &[32], F32)?;
        // The normal projection reads exactly 64 rows. The compact pass
        // consumes the same weights followed by the 32 softplus biases.
        let coeff = self
            .graph
            .upload("recurrent coefficients", &[rates, dt].concat());
        let params = [MIX, QKV, 2048, Q8];
        self.dispatch("project", 12288, Some(&qkv), params);
        self.dispatch("project", 64, Some(&coeff), [MIX, BA, 2048, BF16]);
        let combined = if self.graph.recurrent_projection() {
            let mut b = Builder {
                graph: self.graph,
                checkpoint: self.checkpoint,
                state: &coeff,
                prefix: String::new(),
                ops: vec![],
            };
            b.dispatch("stripe_recurrent_1", (12288 + 64) / 2, Some(&qkv), params);
            b.ops.pop()
        } else {
            None
        };
        Ok(combined)
    }
    fn recurrent(&mut self) -> Result<Option<Dispatch>> {
        let combined = self.recurrent_projections()?;
        let conv = self.tensor("ssm_conv1d.weight", &[4, 8192], F32)?;
        let bias = self.tensor("ssm_dt.bias", &[32], F32)?;
        let decay = self.tensor("ssm_a", &[32], F32)?;
        let norm = self.tensor("ssm_norm.weight", &[128], F32)?;
        self.dispatch("conv", 128, Some(&conv), [0; 4]);
        self.op("l2_norm", 32);
        self.dispatch("softplus", 1, Some(&bias), [0; 4]);
        self.dispatch("delta_net", 128, Some(&decay), [0; 4]);
        let silu = self.checkpoint.model.profile().silu_gate;
        self.dispatch("delta_gate", 32, Some(&norm), [u32::from(silu), 0, 0, 0]);
        self.matrix("ssm_out", Q8, 4096, 2048, ATTN, BLOCK)?;
        Ok(combined)
    }
    fn sparse_index(&mut self, index: usize) -> Result<()> {
        // The indexer sees the same input as ordinary Q/K/V. Raw keys
        // survive chunk boundaries, so a pool may start in an earlier turn.
        const IQ: u32 = 39_216;
        const IK: u32 = IQ + 512;
        let keys = self.ops.len();
        self.matrix("indexer.k_proj", BF16, 2048, 128, MIX, IK)?;
        self.dispatch("qsa_store", 2, None, [IK, 0, 0, 0]);
        let k = self.tensor("indexer.k_norm.weight", &[128], F32)?;
        self.dispatch("qsa_pool", 1, Some(&k), [0; 4]);
        let queries = self.ops.len();
        self.matrix("indexer.q_proj", BF16, 2048, 512, MIX, IQ)?;
        let q = self.tensor("indexer.q_norm.weight", &[128], F32)?;
        self.dispatch("qsa_query", 4, Some(&q), [IQ, 0, 0, 0]);
        self.dispatch(
            "qsa_score",
            (self.graph.context.rows / 4).div_ceil(64),
            None,
            [IQ, 0, 0, 0],
        );
        // Save 32 out of 512 selected pool IDs per attention layer, in
        // the gap after SELECTED. Only sampled decode anchors write here.
        self.dispatch("qsa_select", 1, None, [(index / 4) as u32, 0, 0, 0]);
        for op in &mut self.ops[keys..queries] {
            op.index_work = IndexWork::Keys;
        }
        for op in &mut self.ops[queries..] {
            op.index_work = IndexWork::Select;
        }
        Ok(())
    }
    fn attention(&mut self, index: usize) -> Result<()> {
        if self.checkpoint.model.profile().sparse_attention {
            self.sparse_index(index)?;
        }
        self.stacked_q8(QKV, &[("attn_q", 8192), ("attn_k", 512), ("attn_v", 512)])?;
        let q = self.tensor("attn_q_norm.weight", &[256], F32)?;
        let k = self.tensor("attn_k_norm.weight", &[256], F32)?;
        self.dispatch("rope", 16, Some(&q), [QKV, 0, 512, 0]);
        self.dispatch("rope", 2, Some(&k), [QKV + 8192, 0, 256, 0]);
        self.op("attention_scores", 16 * 33);
        self.op("attention_values", self.graph.kv_cache.value_groups());
        if !self.checkpoint.model.profile().sparse_attention {
            self.op("full_attention", 16);
            self.ops.last_mut().unwrap().enabled = false;
        }
        self.matrix("attn_output", Q8, 4096, 2048, ATTN, BLOCK)
    }
    // The shared gate and expert logits consume the same normalized MIX
    // vector. Append the single FP32 gate to the 256 router rows so the
    // GPU can compute it alongside them without another tiny dispatch.
    fn router(&mut self) -> Result<()> {
        let rows = self.checkpoint.data(
            &format!("{}ffn_gate_inp.weight", self.prefix),
            &[2048, EXPERTS],
            F32,
        )?;
        let gate = self.checkpoint.data(
            &format!("{}ffn_gate_inp_shexp.weight", self.prefix),
            &[2048],
            F32,
        )?;
        let weights = self
            .graph
            .upload("router and shared gate", &[rows, gate].concat());
        self.dispatch(
            "project_router",
            EXPERTS + 1,
            Some(&weights),
            [MIX, 0, 2048, F32],
        );
        Ok(())
    }
    // Contiguous Q8 outputs with the same input can share one dispatch.
    // Upload their rows together, preserving every original scale and code.
    fn stacked_q8(&mut self, dst: u32, parts: &[(&str, usize)]) -> Result<()> {
        let mut rows = 0;
        let mut data = Vec::with_capacity(parts.len());
        for &(name, n) in parts {
            data.push(
                self.checkpoint
                    .q8(&format!("{}{name}.weight", self.prefix), &[2048, n])?,
            );
            rows += n;
        }
        let parts: Vec<&[u8]> = data.iter().map(|d| d.as_ref()).collect();
        let weights = self.graph.upload_q8("stacked Q8 projection", &parts);
        self.dispatch("project", rows, Some(&weights), [MIX, dst, 2048, Q8]);
        Ok(())
    }

    fn shared_ffn(&mut self) -> Result<()> {
        // The shared gate and up projections have the same input. Stack
        // their Q8 rows so prefill can use one dense product, and decode can
        // compute both outputs and the activation in the same workgroup.
        self.stacked_q8(
            SHARED_GATE,
            &[("ffn_gate_shexp", 512), ("ffn_up_shexp", 512)],
        )?;
        self.op("shared_act", 8);
        self.matrix("ffn_down_shexp", Q8, 512, 2048, SHARED_MIX, SHARED_OUT)?;
        self.op("combine_experts", 32);
        self.write_stream();
        Ok(())
    }
}

struct Recovery {
    verify: Vec<Dispatch>,
    mixer: std::ops::Range<usize>,
    commit: Vec<Dispatch>,
}

impl Layer {
    pub(super) fn select_index_work(&mut self, work: IndexWork) {
        if self.index % 4 != 3 {
            return;
        }
        // Attention has no recurrent recovery plan. Both direct and profiled
        // paths must use the same dispatch set for the duration of a request.
        let configure = |ops: &mut [Dispatch]| {
            let full = ops.iter().any(|op| op.name == "full_attention");
            for op in ops {
                op.enabled = match op.name {
                    "full_attention" => work == IndexWork::Select,
                    "attention_scores" | "attention_values" if full => work != IndexWork::Select,
                    _ => op.index_work <= work,
                }
            }
        };
        configure(&mut self.before[self.mixer_range.clone()]);
        if let Some(plan) = &mut self.compact {
            configure(&mut plan.before[plan.mixer.clone()]);
        }
    }

    pub(super) fn switch_session(&mut self, graph: &DeviceGraph) {
        if graph.pages.is_some() && self.index % 4 == 3 {
            return;
        }
        self.state =
            graph.session_group(&self.state).expect("chat state group")[graph.slot].clone();
        for op in &mut self.before {
            op.switch_session(graph.slot);
        }
        if let Some(plan) = &mut self.recovery {
            for op in plan.verify.iter_mut().chain(&mut plan.commit) {
                op.switch_session(graph.slot);
            }
        }
        if let Some(plan) = &mut self.compact {
            for op in plan
                .before
                .iter_mut()
                .chain(plan.verify.iter_mut().flatten())
            {
                op.switch_session(graph.slot);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn select_decode_kernels(
        &mut self,
        graph: &DeviceGraph,
        rank: bool,
        moves: bool,
        greedy: bool,
    ) {
        if let Some(router) = &mut self.router {
            for op in router.ops.iter_mut().chain(&mut router.window) {
                op.select_route(graph, rank, moves);
            }
        }
        if let Some(plan) = &mut self.compact {
            for op in &mut plan.before[plan.mixer.clone()] {
                op.select_greedy(graph, greedy);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn select_window(&mut self, graph: &DeviceGraph, project: bool, delta: bool) {
        let verify = self.recovery.iter_mut().flat_map(|r| &mut r.verify);
        for op in self.before.iter_mut().chain(&mut self.after).chain(verify) {
            op.select_window(graph, project, delta);
        }
        if let Some(plan) = &mut self.compact {
            for op in plan
                .before
                .iter_mut()
                .chain(plan.verify.iter_mut().flatten())
                .chain(&mut plan.shared)
            {
                op.select_block(graph.projection_modes);
            }
        }
    }
    #[cfg(test)]
    pub(super) fn select_expert_decode(&mut self, graph: &DeviceGraph, packed: bool) {
        self.decode_experts = if packed {
            Dispatch::decode_experts(graph, &self.after)
        } else {
            Some(Dispatch::previous_experts(graph, &self.after))
        };
    }

    #[cfg(test)]
    pub fn expert_lanes(&mut self, graph: &DeviceGraph, lanes: u32) {
        for op in &mut self.after[..2] {
            op.expert_lanes(graph, lanes);
        }
    }
    /// Keep speculative changes after the live state. Verification uses
    /// the same plan except for the three operations that mutate it.
    fn prepare_recovery(&mut self, graph: &DeviceGraph, checkpoint: &Checkpoint) {
        if self.index % 4 == 3 {
            return;
        }
        let mut b = Builder {
            graph,
            checkpoint,
            state: &self.state,
            prefix: String::new(),
            ops: vec![],
        };
        b.op("commit_prefix", commit_groups(self.index == 1));
        self.recovery = Some(Recovery {
            verify: self.before.iter().map(|op| op.verifier(graph)).collect(),
            mixer: self.mixer_range.clone(),
            commit: b.ops,
        });
    }

    pub(super) fn clear_state(&self, encoder: &mut CommandEncoder) {
        // Every verifier overwrites all the entries it will commit.
        let bytes = (self.index % 4 != 3).then_some((LIVE_WORDS * 4) as u64);
        encoder.clear_buffer(&self.state, 0, bytes);
    }

    #[cfg(test)]
    pub(super) fn swap_recovery(&mut self) {
        std::mem::swap(&mut self.recovery, &mut self.alternate);
    }

    /// Old copy/restore path retained only for paired A/B measurements.
    #[cfg(test)]
    pub(super) fn prepare_snapshot(&mut self, graph: &DeviceGraph, checkpoint: &Checkpoint) {
        if self.index % 4 == 3 {
            return;
        }
        self.snapshot = Some(storage(&graph.device, "recurrent rollback", LIVE_WORDS * 4));
        const QKV_WIDTH: u32 = 8192;
        let size = QKV_WIDTH + 64 + if self.index == 1 { 8192 } else { 0 };
        let tape = storage(
            &graph.device,
            "verification inputs",
            size as usize * BATCH * 4,
        );
        let mut b = Builder {
            graph,
            checkpoint,
            state: &tape,
            prefix: String::new(),
            ops: vec![],
        };
        let mut verify = Vec::new();
        let mut repair = Vec::new();
        let mut mixer = self.mixer_range.clone();
        let mut dst = 0;
        for op in &self.before {
            let spans: &[(u32, u32)] = match op.name {
                "ple_conv" => &[(NORM, 8192)],
                "conv" => &[(QKV, QKV_WIDTH), (BA, 64)],
                _ => &[],
            };
            for &(src, width) in spans {
                let args = [src, width, dst, 0];
                b.dispatch("save_input", (width / 64) as usize, None, args);
                verify.append(&mut b.ops);
                b.dispatch("restore_input", (width / 64) as usize, None, args);
                repair.append(&mut b.ops);
                dst += width * BATCH as u32;
                if op.name == "ple_conv" {
                    mixer.start += 1;
                }
                mixer.end += 1;
            }
            verify.push(op.clone());
            if matches!(
                op.name,
                "ple_conv" | "conv" | "l2_norm" | "softplus" | "delta_net"
            ) {
                repair.push(op.clone());
            }
        }
        assert_eq!(dst, size * BATCH as u32);
        self.alternate = Some(Recovery {
            verify,
            mixer,
            commit: repair,
        });
    }

    pub(super) fn commit(&self, pass: &mut ComputePass<'_>, n: usize) {
        if let Some(recovery) = &self.recovery {
            for op in &recovery.commit {
                op.run(pass, n, false);
            }
        }
    }

    pub(super) fn commit_slots(&self, pass: &mut ComputePass<'_>, mask: u8) {
        if let Some(recovery) = &self.recovery {
            for op in &recovery.commit {
                // Each slot reads its own committed length from the header.
                op.run_multi(pass, 1, false, mask);
            }
        }
    }

    /// Qwen4 supplies the completed layer through its next hyperconnection
    /// read. MIX is overwritten later in this layer, so save it immediately.
    pub(super) fn capture(&mut self, graph: &DeviceGraph, checkpoint: &Checkpoint, offset: u32) {
        let mut b = Builder {
            graph,
            checkpoint,
            state: &self.state,
            prefix: String::new(),
            ops: vec![],
        };
        b.dispatch("capture_target", 32, None, [MIX, offset, 0, 0]);
        self.before
            .insert(self.mixer_range.start, b.ops.pop().unwrap());
        self.mixer_range.start += 1;
        self.mixer_range.end += 1;
        self.prepare_recovery(graph, checkpoint);
        if self.compact.is_some() {
            self.prepare_compact(graph);
        }
    }
    #[cfg(test)]
    pub(super) fn reductions(&mut self, graph: &DeviceGraph, dense: bool, experts: bool) {
        for op in self.before.iter_mut().chain(&mut self.after) {
            op.reductions(graph, dense, experts);
        }
    }
    pub(super) fn select_prefill(
        &mut self,
        pipeline: Option<&wgpu::ComputePipeline>,
        matrix: bool,
    ) {
        for dispatch in self.before.iter_mut().chain(&mut self.after) {
            dispatch.select_prefill(pipeline, matrix);
        }
    }
    pub fn uses_prompt_delta(&self, n: usize, tiled: bool) -> bool {
        self.before[self.mixer_range.clone()]
            .iter()
            .any(|op| op.prompt_delta(n, tiled).is_some())
    }
    #[cfg(test)]
    pub fn select_prompt_delta(&mut self, graph: &DeviceGraph, enabled: bool) {
        for dispatch in &mut self.before[self.mixer_range.clone()] {
            dispatch.select_prompt_delta(graph, enabled);
        }
    }
    #[cfg(test)]
    pub fn select_mixers(&mut self, graph: &DeviceGraph, attention: bool, recurrent: bool) {
        for dispatch in &mut self.before[self.mixer_range.clone()] {
            dispatch.select_mixers(graph, attention, recurrent);
        }
    }
    pub fn load_dense(
        graph: &mut DeviceGraph,
        checkpoint: &Checkpoint,
        index: usize,
    ) -> Result<Self> {
        let recurrent = index % 4 != 3;
        let state = if recurrent {
            let bytes = (LIVE_WORDS + journal_words(index == 1)) * 4;
            graph.session_storage("layer state", bytes)?
        } else if graph.pages.is_some() {
            super::device::storage(&graph.device, "unmapped attention", 4)
        } else {
            graph.attention_storage()?
        };
        let mut b = Builder {
            graph,
            checkpoint,
            state: &state,
            prefix: format!("blk.{index}."),
            ops: vec![],
        };
        if checkpoint.model.profile().per_layer_embeddings && index == 1 {
            b.ple()?;
        }
        b.read_stream("attn_norm.weight", "hc_attn", Q8)?;
        let begin = b.ops.len();
        let recurrent_projection = if recurrent {
            b.recurrent()?
        } else {
            b.attention(index)?;
            None
        };
        let mixer_range = begin..b.ops.len();
        b.write_stream();
        b.read_stream("post_attention_norm.weight", "hc_ffn", BF16)?;
        b.router()?;
        let before = std::mem::take(&mut b.ops);
        b.shared_ffn()?;
        let after = std::mem::take(&mut b.ops);
        b.op("gather_scores", 1);
        let gather = b.ops.pop().unwrap();
        let mut layer = Self {
            gather,
            before,
            recovery: None,
            mixer_range,
            recurrent_projection,
            after,
            compact: None,
            decode_experts: None,
            state,
            #[cfg(test)]
            snapshot: None,
            #[cfg(test)]
            alternate: None,
            // Replaced by bind_pool before the engine can run.
            pool: graph.dummy.clone(),
            router: None,
            index,
            cache: Cache::new(0),
            stream: Default::default(),
            latest: vec![],
        };
        layer.prepare_recovery(graph, checkpoint);
        Ok(layer)
    }

    pub(super) fn bind_pages(&mut self, graph: &DeviceGraph, state: Buffer) {
        for op in &mut self.before {
            op.rebind_pages(graph, &state);
        }
        self.state = state;
        if self.compact.is_some() {
            self.prepare_compact(graph);
        }
    }

    /// Release bindings between timed layout trials, keeping the host bank.
    #[cfg(test)]
    pub(super) fn detach_pool(&mut self, graph: &DeviceGraph) -> Buffer {
        self.compact = None;
        self.decode_experts = None;
        self.after.drain(..2);
        self.cache = Cache::new(0);
        self.pool = graph.dummy.clone();
        self.router
            .take()
            .expect("layout trials require GPU routing")
            .backing
    }

    pub fn bind_pool(&mut self, graph: &DeviceGraph, checkpoint: &Checkpoint, pool: Buffer) {
        debug_assert_eq!(self.cache.capacity(), 0);
        self.cache = Cache::new(pool.size() as usize / checkpoint.widths.0[self.index]);
        self.cache.stride = checkpoint.widths.0[self.index];
        self.install_pool(graph, checkpoint, pool);
        if graph.short_windows() {
            self.prepare_compact(graph);
        }
    }

    /// Only the first two post-mixer ops and the router bind the expert pool.
    /// Keep dense weights, the compact schedule, KV and recurrent state live.
    pub(super) fn replace_pool(
        &mut self,
        graph: &DeviceGraph,
        checkpoint: &Checkpoint,
        pool: Buffer,
    ) {
        self.after.drain(..2);
        self.install_pool(graph, checkpoint, pool);
        if let Some(old) = self.router.take() {
            self.router = Some(Router::bind(
                graph,
                checkpoint,
                self.index,
                &self.pool,
                old.backing,
            ));
        }
    }

    fn install_pool(&mut self, graph: &DeviceGraph, checkpoint: &Checkpoint, pool: Buffer) {
        debug_assert_eq!(
            self.cache.capacity(),
            pool.size() as usize / checkpoint.widths.0[self.index]
        );
        let mut b = Builder {
            graph,
            checkpoint,
            // Expert ops never access recurrent or KV state. A live
            // attention buffer here would outlast the next page resize.
            state: &graph.dummy,
            prefix: String::new(),
            ops: vec![],
        };
        let params = [0, 0, (checkpoint.widths.0[self.index] / 4) as u32, 0];
        b.dispatch("expert_gate_up", 512, Some(&pool), params);
        b.dispatch("expert_down", 2048, Some(&pool), params);
        self.decode_experts = Dispatch::decode_experts(graph, &b.ops);
        self.after.splice(..0, b.ops);
        self.pool = pool;
    }

    fn prepare_compact(&mut self, graph: &DeviceGraph) {
        // Keep the mixer intact so profiling can measure it separately.
        let mut before = Dispatch::compact(graph, &self.before[..self.mixer_range.start]);
        let start = before.len();
        let ops = &self.before[self.mixer_range.clone()];
        if let Some(projection) = &self.recurrent_projection {
            let [qkv, rates, conv, norm, plus, tail @ ..] = ops else {
                unreachable!()
            };
            debug_assert_eq!(
                [qkv.name, rates.name, conv.name, norm.name, plus.name],
                ["project", "project", "conv", "l2_norm", "softplus"]
            );
            before.extend([projection.clone(), conv.clone(), norm.clone()]);
            before.extend_from_slice(tail);
        } else {
            before.extend_from_slice(ops);
        }
        let mixer = start..before.len();
        before.extend(Dispatch::compact(
            graph,
            &self.before[self.mixer_range.end..],
        ));
        let verify = self
            .recovery
            .as_ref()
            .map(|_| before.iter().map(|op| op.verifier(graph)).collect());
        for op in &mut before[mixer.clone()] {
            op.select_greedy(graph, true);
        }
        let shared = Dispatch::compact(graph, &self.after[2..]);
        let saved = (self.before.len() + self.after.len() - 2 - before.len() - shared.len()) as u64;
        self.compact = Some(Compact {
            before,
            verify,
            mixer,
            shared,
            saved,
        });
    }

    fn direct_experts(&self, graph: &DeviceGraph, n: usize) -> &[Dispatch] {
        let decoding = (n <= BATCH || graph.active_mask != 0)
            && self.cache.decoding()
            && graph.short_windows();
        #[cfg(test)]
        let decoding = decoding && !graph.disable_decode_experts;
        match &self.decode_experts {
            Some(pair) if decoding => pair,
            _ => &self.after[..2],
        }
    }

    /// Adjacent GPU-routed layers can stay in a single compute pass.
    /// A host readback or an indirect, multi-wave planner ends that pass.
    pub fn record_direct(&self, graph: &DeviceGraph, pass: &mut ComputePass<'_>, n: usize) -> u64 {
        let router = self
            .router
            .as_ref()
            .expect("direct GPU routing requires a bank");
        let (before, shared, saved) = if graph.fuse_decode
            && let Some(plan) = &self.compact
        {
            (
                plan.before(graph.verifying),
                plan.shared.as_slice(),
                plan.saved,
            )
        } else {
            let before = match (&self.recovery, graph.verifying) {
                (Some(r), true) => &r.verify,
                _ => &self.before,
            };
            (before.as_slice(), &self.after[2..], 0)
        };
        for op in before {
            if graph.active_mask != 0 {
                op.run_multi(pass, n, true, graph.active_mask);
            } else {
                op.run(pass, n, true);
            }
        }
        #[cfg(test)]
        if graph.overlap_decode && graph.short_windows() && !self.cache.permanent() {
            let (fill, plan) = router.decode(n).split_last().unwrap();
            for op in plan {
                op.run(pass, n * TOP, false);
            }
            fill.overlap_gate(graph, pass, n * TOP);
            self.direct_experts(graph, n)[1].run(pass, n * TOP, false);
            for op in shared {
                op.run(pass, n, graph.tiled);
            }
            return saved;
        }
        for op in router.decode(n) {
            op.run(pass, n * TOP, false);
        }
        self.record_tail(graph, pass, n, n * TOP, shared);
        saved
    }

    fn record_tail(
        &self,
        graph: &DeviceGraph,
        pass: &mut ComputePass<'_>,
        n: usize,
        assignments: usize,
        shared: &[Dispatch],
    ) {
        for op in self.direct_experts(graph, n) {
            op.run(pass, assignments, false);
        }
        for op in shared {
            op.run(pass, n, graph.tiled);
        }
    }

    pub fn forward(
        &mut self,
        graph: &mut DeviceGraph,
        weights: &Checkpoint,
        n: usize,
        routing: Routing<'_>,
        mut encoder: CommandEncoder,
        profiler: &mut Profiler,
    ) -> Result<CommandEncoder> {
        let mut shared = &self.after[2..];
        let (before, range) = if graph.fuse_decode
            && graph.tiled
            && (n <= BATCH || graph.active_mask != 0)
            && self.cache.decoding()
            && !matches!(routing, Routing::Hybrid(_))
            && let Some(plan) = &self.compact
        {
            profiler.stats.fused_dispatches += plan.saved;
            shared = &plan.shared;
            (plan.before(graph.verifying), plan.mixer.clone())
        } else {
            match (&self.recovery, graph.verifying) {
                (Some(r), true) => (r.verify.as_slice(), r.mixer.clone()),
                _ => (self.before.as_slice(), self.mixer_range.clone()),
            }
        };
        if graph.active_mask != 0 {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for op in before {
                op.run_multi(&mut pass, n, graph.tiled, graph.active_mask);
            }
        } else if profiler.has_gpu_timers() {
            let mixer = if self.index % 4 != 3 {
                Stage::Recurrent
            } else {
                Stage::Attention
            };
            run(
                &mut encoder,
                &before[..range.start],
                n,
                profiler,
                Stage::Mix,
                graph.tiled,
            );
            run(
                &mut encoder,
                &before[range.clone()],
                n,
                profiler,
                mixer,
                graph.tiled,
            );
            run(
                &mut encoder,
                &before[range.end..],
                n,
                profiler,
                Stage::Mix,
                graph.tiled,
            );
        } else {
            run(&mut encoder, before, n, profiler, Stage::Mix, graph.tiled);
        }
        // Only the direct decode path can use this pair. Indirect prompt
        // dispatches and padded matrix tiles have their own workgroup sizes.
        if matches!(routing, Routing::Gpu) {
            let router = self
                .router
                .as_ref()
                .expect("GPU routing requires a packed bank");
            if (n > BATCH && graph.active_mask == 0) || !self.cache.fits_window(n) {
                let planner = router
                    .prompt
                    .as_ref()
                    .expect("grouped routing requires a compatible expert pool");
                run(
                    &mut encoder,
                    planner.plan_for(n <= BATCH || graph.active_mask != 0),
                    n,
                    profiler,
                    Stage::Mix,
                    false,
                );
                planner.run(&mut encoder, profiler, n, graph.prompt_matrices(n));
            } else {
                let ops = router.decode(n);
                run(&mut encoder, ops, n * TOP, profiler, Stage::Mix, false);
                run(
                    &mut encoder,
                    self.direct_experts(graph, n),
                    n * TOP,
                    profiler,
                    Stage::Routed,
                    false,
                );
            }
            run(
                &mut encoder,
                shared,
                n,
                profiler,
                Stage::Shared,
                graph.tiled,
            );
            return Ok(encoder);
        }
        profiler.stats.route_readbacks += 1;
        let large = n >= super::prefill::MIN_ROWS && graph.grouped_prefill();
        let data = if matches!(routing, Routing::Hybrid(_)) {
            graph.read_hybrid(encoder, MIX as usize, n, profiler)?
        } else if large {
            const _: () = assert!(super::MAX_PREFILL * EXPERTS <= VOCAB);
            run(
                &mut encoder,
                std::slice::from_ref(&self.gather),
                n,
                profiler,
                Stage::Mix,
                false,
            );
            graph.read(encoder, graph.logits, 0, n * EXPERTS, 1, profiler)?
        } else {
            graph.read(encoder, 0, STRIDE, EXPERTS, n, profiler)?
        };
        if large {
            // The shared projections need MIX but no routed values. Only the
            // final combine and inject read the per-rank contributions.
            let (independent, combine) = shared.split_at(shared.len() - 2);
            let mut parallel = graph.encoder();
            run(
                &mut parallel,
                independent,
                n,
                profiler,
                Stage::Shared,
                graph.tiled,
            );
            let t = Instant::now();
            graph.queue.submit([parallel.finish()]);
            profiler.stats.submit_ms += ms(t);
            shared = combine;
        }
        let (scores, inputs) = data.split_at(n * EXPERTS);
        if let Some(belt) = &mut graph.belt {
            belt.recall();
        }
        let route_start = Instant::now();
        let choices = scores
            .chunks_exact(EXPERTS)
            .map(route)
            .collect::<Result<Vec<_>>>()
            .with_context(|| {
                format!("expert routing failed in layer {} for {n} rows", self.index)
            })?;
        let ids: Vec<_> = choices.iter().flatten().map(|&(id, _)| id).collect();
        let experts = Experts::load(weights, self.index)?;
        let mut waves = self.cache.schedule(&ids);
        let cold = if matches!(routing, Routing::Hybrid(_)) {
            self.cache.split_cold(&ids, &mut waves)
        } else {
            Vec::new()
        };
        profiler.stats.routing_ms += ms(route_start);
        let mut next = graph.encoder();
        for (index, wave) in waves.iter().enumerate() {
            let t = Instant::now();
            let selections: Vec<_> = wave.iter().map(|&i| ids[i]).collect();
            let decode = self.cache.decoding();
            let mut misses = Vec::new();
            let slots = self
                .cache
                .lookup(&selections, |id, slot| misses.push((id, slot)))?;
            let upload = Instant::now();
            let stride = self.cache.stride;
            profiler.stats.host_fills += misses.len() as u64;
            profiler.stats.uploaded_bytes += (misses.len() * stride) as u64;
            if let Some(router) = &self.router {
                for (id, slot) in misses {
                    next.copy_buffer_to_buffer(
                        &router.backing,
                        (id * stride) as u64,
                        &self.pool,
                        (slot * stride) as u64,
                        stride as u64,
                    );
                    profiler.stats.upload_calls += 1;
                }
            } else {
                // A subsequent admission may evict the current RAM entry.
                // Copy it immediately. Only immutable GGUF reads can wait.
                misses.retain(|&(id, slot)| {
                    if let Some(parts) = self.stream.access(id, decode, || experts.parts(id)) {
                        profiler.stats.upload_calls +=
                            stage_expert(graph, &mut next, &self.pool, slot, parts);
                        false
                    } else {
                        true
                    }
                });
                if misses.len() >= 4
                    && let Some(belt) = graph.belt.as_mut()
                {
                    profiler.stats.upload_calls += super::staging::stage_wave(
                        belt,
                        &mut next,
                        &self.pool,
                        &mut misses,
                        &experts,
                    );
                } else {
                    for (id, slot) in misses {
                        profiler.stats.upload_calls +=
                            stage_expert(graph, &mut next, &self.pool, slot, experts.parts(id));
                    }
                }
            }
            let staging = ms(upload);
            if let Some(belt) = &mut graph.belt {
                belt.finish();
            }
            let mut params = Vec::with_capacity(wave.len());
            for (&i, slot) in wave.iter().zip(slots) {
                params.push([i as f32, slot as f32, choices[i / TOP][i % TOP].1]);
            }
            let matrix = graph
                .expert_matrices
                .as_ref()
                .filter(|_| {
                    n > BATCH
                        && graph.active_mask == 0
                        && graph.expert_kernel == super::ExpertKernel::Matrix
                })
                .map(|pipes| {
                    let plan =
                        super::expert_kernel::Tiles::pack(&mut params, graph.grouped_prefill());
                    plan.upload(graph, &params);
                    profiler.stats.expert_matrix_rows += plan.rows as u64;
                    profiler.stats.expert_matrix_tiles += plan.count as u64;
                    profiler.stats.expert_matrix_pairs += plan.pairs as u64;
                    (pipes, plan)
                });
            if matrix.is_none() {
                graph.write(JOBS, bytemuck::cast_slice(&params));
            }
            profiler.stats.staging_ms += staging;
            profiler.stats.routing_ms += ms(t) - staging;
            if let Some((pipes, plan)) = matrix {
                let t = Instant::now();
                let mut pass = next.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    timestamp_writes: profiler.timestamps(Stage::Routed),
                    ..Default::default()
                });
                pipes.run(&mut pass, &self.after[..2], &plan);
                drop(pass);
                profiler.stats.recording_ms += ms(t);
            } else if graph.group_decode
                && self.cache.decoding()
                && n <= BATCH
                && matches!(routing, Routing::Host)
                && !profiler.has_gpu_timers()
                && index + 1 == waves.len()
            {
                // The route readback is a hard boundary. Once the final wave
                // has all its weights, the shared branch needs no host work.
                let start = Instant::now();
                let mut pass = next.begin_compute_pass(&Default::default());
                self.record_tail(graph, &mut pass, n, wave.len(), shared);
                drop(pass);
                shared = &[];
                profiler.stats.recording_ms += ms(start);
                profiler.stats.saved_compute_passes += 1;
            } else {
                run(
                    &mut next,
                    self.direct_experts(graph, n),
                    wave.len(),
                    profiler,
                    Stage::Routed,
                    graph.tiled,
                );
            }
            // Queue writes precede the next submission. Submit this wave before
            // overwriting slots, without waiting for the GPU between waves.
            if index + 1 < waves.len() {
                let t = Instant::now();
                graph.queue.submit([next.finish()]);
                if let Some(belt) = &mut graph.belt {
                    belt.recall();
                }
                profiler.stats.submit_ms += ms(t);
                next = graph.encoder();
            }
        }
        if n == 1 {
            self.cache.finish_row(&ids);
        }
        self.latest = ids;
        if let Routing::Hybrid(cpu) = routing
            && !cold.is_empty()
        {
            // Submit resident experts and shared projections before starting
            // host work. Only combine_experts and inject need the CPU results.
            let (independent, combine) = shared.split_at(shared.len() - 2);
            debug_assert_eq!(combine[0].name, "combine_experts");
            run(
                &mut next,
                independent,
                n,
                profiler,
                Stage::Shared,
                graph.tiled,
            );
            let t = Instant::now();
            graph.queue.submit([next.finish()]);
            profiler.stats.submit_ms += ms(t);
            let t = Instant::now();
            let results = cpu.compute(&experts, &choices, &cold, inputs);
            profiler.stats.cpu_expert_ms += ms(t);
            profiler.stats.cpu_experts += cold.len() as u64;
            profiler.stats.cpu_result_bytes += (results.len() * 4) as u64;
            let t = Instant::now();
            for (&i, row) in cold.iter().zip(results.chunks_exact(WIDTH)) {
                graph.write(i / TOP * STRIDE + PARTS + i % TOP * WIDTH, row);
            }
            profiler.stats.staging_ms += ms(t);
            next = graph.encoder();
            shared = combine;
        }
        if !shared.is_empty() {
            run(&mut next, shared, n, profiler, Stage::Shared, graph.tiled);
        }
        Ok(next)
    }
}

/// The three GGUF tensors are separate. Pack one cache slot directly
/// into reusable mapped staging memory without a second CPU copy.
fn stage_expert(
    graph: &mut DeviceGraph,
    encoder: &mut CommandEncoder,
    pool: &Buffer,
    slot: usize,
    parts: [&[u8]; 3],
) -> u64 {
    let stride: usize = parts.iter().map(|p| p.len()).sum();
    let base = (slot * stride) as u64;
    let mut dst = 0;
    if let Some(belt) = &mut graph.belt {
        let mut chunk = belt.write_buffer(
            encoder,
            pool,
            base,
            wgpu::BufferSize::new(stride as u64).unwrap(),
        );
        super::staging::pack(chunk.slice(..), parts);
        1
    } else {
        // Reference transfer path used for paired measurements.
        for src in parts {
            graph.queue.write_buffer(pool, base + dst as u64, src);
            dst += src.len();
        }
        3
    }
}

pub(super) struct Head {
    mix: Vec<Dispatch>,
    logits: Vec<Dispatch>,
    // Additional handles to the same resident buffers, never a second head.
    pub(super) shards: Vec<Buffer>,
    selection: Vec<Dispatch>,
    #[cfg(test)]
    pub accept: Option<Dispatch>,
}
impl Head {
    #[cfg(test)]
    pub(super) fn select_window(&mut self, graph: &DeviceGraph, project: bool) {
        for op in self.mix.iter_mut().chain(&mut self.logits) {
            op.select_window(graph, project, false);
        }
    }
    pub(super) fn score_draft(&self, pass: &mut ComputePass<'_>) {
        for op in &self.logits {
            op.run(pass, 7, true);
        }
    }
    #[cfg(test)]
    pub(super) fn reductions(&mut self, graph: &DeviceGraph, dense: bool) {
        for op in self.mix.iter_mut().chain(&mut self.logits) {
            op.reductions(graph, dense, false);
        }
    }
    pub fn load(graph: &DeviceGraph, checkpoint: &Checkpoint, state: &Buffer) -> Result<Self> {
        let mut b = Builder {
            graph,
            checkpoint,
            state,
            prefix: String::new(),
            ops: vec![],
        };
        b.read_stream("output_norm.weight", "output_hc", BF16)?;
        let mix = std::mem::take(&mut b.ops);
        let head = checkpoint.q8("output.weight", &[2048, VOCAB])?;
        let mut first = 0;
        let mut shards = Vec::new();
        for chunk in head.chunks(super::draft_vocab::SHARD * 2176) {
            let matrix = graph.upload_q8("output", &[chunk]);
            let rows = chunk.len() / 2176;
            b.dispatch(
                "project",
                rows,
                Some(&matrix),
                [MIX, (graph.logits + first) as u32, 2048, Q8],
            );
            first += rows;
            shards.push(matrix);
        }
        let logits = std::mem::take(&mut b.ops);
        b.op("argmax", 128);
        b.dispatch("argmax", 1, None, [1, 0, 0, 0]);
        let selection = std::mem::take(&mut b.ops);
        #[cfg(test)]
        let accept = graph.short_windows().then(|| {
            b.dispatch(
                "accept_prefix",
                1,
                None,
                [(1 + super::LAYERS * TOP) as u32, 0, 0, 0],
            );
            b.ops.pop().unwrap()
        });
        Ok(Self {
            mix,
            logits,
            shards,
            selection,
            #[cfg(test)]
            accept,
        })
    }
    pub fn record(
        &self,
        graph: &DeviceGraph,
        encoder: &mut CommandEncoder,
        n: usize,
        outputs: usize,
        profiler: &mut Profiler,
    ) {
        run(encoder, &self.mix, n, profiler, Stage::Head, graph.tiled);
        run(
            encoder,
            &self.logits,
            outputs,
            profiler,
            Stage::Head,
            graph.tiled,
        );
        if graph.gpu_argmax {
            run(
                encoder,
                &self.selection,
                outputs,
                profiler,
                Stage::Head,
                graph.tiled,
            );
        }
    }

    pub fn commit_results(
        values: &[f32],
        n: usize,
        outputs: usize,
        routed: &mut [Layer],
        profiler: &mut Profiler,
    ) -> Result<Vec<u32>> {
        let (ids, feedback) = values.split_at(outputs);
        for (layer, row) in routed.iter_mut().zip(feedback.chunks_exact(n * TOP)) {
            layer.latest = routing::commit(&mut layer.cache, row, profiler)?;
        }
        anyhow::ensure!(
            ids.iter().all(|&v| v >= 0. && v < VOCAB as f32),
            "nonfinite logits"
        );
        Ok(ids.iter().map(|&v| v as u32).collect())
    }

    pub fn forward(
        &self,
        graph: &mut DeviceGraph,
        mut encoder: CommandEncoder,
        n: usize,
        outputs: usize,
        routed: &mut [Layer],
        profiler: &mut Profiler,
    ) -> Result<Vec<u32>> {
        self.record(graph, &mut encoder, n, outputs, profiler);
        profiler.stats.result_readbacks += 1;
        if graph.gpu_argmax {
            if n > BATCH && graph.active_mask == 0 && !routed.is_empty() {
                return super::prompt::finish(graph, encoder, routed, n, outputs, profiler);
            }
            let values = graph.read_target(encoder, outputs + routed.len() * n * TOP, profiler)?;
            return Self::commit_results(&values, n, outputs, routed, profiler);
        }
        let logits = graph.read(encoder, graph.logits, VOCAB, VOCAB, outputs, profiler)?;
        let t = Instant::now();
        let mut tokens = vec![];
        for row in logits.chunks_exact(VOCAB) {
            anyhow::ensure!(row.iter().all(|v| v.is_finite()), "nonfinite logits");
            let mut best = 0;
            for i in 1..VOCAB {
                if row[i] > row[best] {
                    best = i;
                }
            }
            tokens.push(best as u32);
        }
        profiler.stats.selection_ms += ms(t);
        Ok(tokens)
    }
}
fn run(
    encoder: &mut CommandEncoder,
    dispatches: &[Dispatch],
    n: usize,
    profiler: &mut Profiler,
    stage: Stage,
    tiled: bool,
) {
    let t = Instant::now();
    let mut pass: ComputePass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        timestamp_writes: profiler.timestamps(stage),
        ..Default::default()
    });
    for op in dispatches {
        op.run(&mut pass, n, tiled);
    }
    drop(pass);
    profiler.stats.recording_ms += ms(t);
}
#[test]
#[ignore = "requires the Qwen4 GGUF and a Vulkan GPU with subgroup shuffles"]
fn recurrent_projection_parity() -> Result<()> {
    let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), true);
    if !graph.recurrent_projection() {
        return Ok(());
    }
    let checkpoint = Checkpoint::open(std::path::Path::new(super::DEFAULT_DIR))?;
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &graph.dummy,
        prefix: "blk.0.".into(),
        ops: vec![],
    };
    let fused = b.recurrent()?.unwrap();
    // Compare the Q8 projection, coefficients and softplus, before convolution.
    let separate = [b.ops[0].clone(), b.ops[1].clone(), b.ops[4].clone()];
    const WIDTH: usize = 12288 + 64;
    let mut seed = 21u32;
    for t in 0..TARGET_ROWS {
        let row = (0..2048)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608. - 1.
            })
            .collect::<Vec<_>>();
        graph.write(t * STRIDE + MIX as usize, &row);
    }
    for n in [1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32]
        .into_iter()
        .filter(|&n| n <= TARGET_ROWS)
    {
        let mut trial = |ops: &[Dispatch]| -> Result<Vec<f32>> {
            graph.write(BATCH_INFO, &[n as f32, 0.]);
            for t in 0..TARGET_ROWS {
                graph.write(t * STRIDE + QKV as usize, &vec![f32::NAN; WIDTH]);
            }
            let mut encoder = graph.encoder();
            run(&mut encoder, ops, n, &mut profiler, Stage::Recurrent, true);
            graph.read(
                encoder,
                QKV as usize,
                STRIDE,
                WIDTH,
                TARGET_ROWS,
                &mut profiler,
            )
        };
        let expected = trial(&separate)?;
        let actual = trial(std::slice::from_ref(&fused))?;
        for (i, &v) in actual.iter().enumerate() {
            if i < n * WIDTH {
                assert!(v.is_finite());
                assert_eq!(
                    expected[i].to_bits(),
                    v.to_bits(),
                    "n={n}, row {}, col {}",
                    i / WIDTH,
                    i % WIDTH
                );
            } else {
                assert!(v.is_nan());
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the Qwen4 GGUF and a Vulkan GPU"]
fn decode_fusion_parity() -> Result<()> {
    let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), true);
    let state = storage(&graph.device, "fusion test state", 4);
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let checkpoint = Checkpoint::open(std::path::Path::new(super::DEFAULT_DIR))?;
    let mut seed = 41u32;
    let input: Vec<f32> = (0..BATCH * STRIDE)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 8388608. - 1.
        })
        .collect();
    for (stage, kind) in [("hc_ffn_down_inject", BF16), ("hc_attn_down_inject", Q8)] {
        let mut b = Builder {
            graph: &graph,
            checkpoint: &checkpoint,
            state: &state,
            prefix: "blk.0.".into(),
            ops: vec![],
        };
        b.matrix(stage, kind, 8192, 260, NORM, LOW)?;
        b.op("compress", 4);
        let up = if kind == Q8 {
            "hc_attn_up"
        } else {
            "hc_ffn_up"
        };
        b.matrix(up, kind, 256, 8192, LOW, GATES)?;
        b.op("mix_streams", 32);
        b.shared_ffn()?;
        let fused = Dispatch::compact(&graph, &b.ops);
        assert_eq!(
            fused.len(),
            if crate::gpu::Gpu::open().subgroup_reductions() {
                5
            } else {
                6
            }
        );
        for n in 1..=BATCH {
            let mut execute = |ops: &[Dispatch]| -> Result<Vec<f32>> {
                graph.write(0, &input);
                graph.write(BATCH_INFO, &[n as f32, 0.]);
                let mut encoder = graph.encoder();
                run(&mut encoder, ops, n, &mut profiler, Stage::Mix, true);
                graph.read(encoder, 0, STRIDE, STRIDE, BATCH, &mut profiler)
            };
            let previous = execute(&b.ops)?;
            let current = execute(&fused)?;
            for t in 0..BATCH {
                // Compare all live values including injection gains, and
                // check that padding beyond the active window stays intact.
                for (start, len) in [
                    (LOW as usize, 260),
                    (MIX as usize, 2048),
                    (SHARED_MIX as usize, 512),
                    (SHARED_OUT as usize, 2048),
                    (STREAM, 8192),
                ] {
                    let base = t * STRIDE + start;
                    for i in base..base + len {
                        let expected = if t < n { previous[i] } else { input[i] };
                        assert!(current[i].is_finite());
                        assert_eq!(
                            expected.to_bits(),
                            current[i].to_bits(),
                            "{stage} n={n} row={t} offset={}",
                            i - t * STRIDE
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the Qwen4 GGUF and a Vulkan GPU"]
fn cpu_experts_match_shader() -> Result<()> {
    use super::cache::EXPERTS;
    let graph = DeviceGraph::new(crate::gpu::Gpu::open());
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let checkpoint = Checkpoint::open(std::path::Path::new(super::DEFAULT_DIR))?;
    let cpu = CpuExperts::new()?;
    let mut inputs = vec![0.; 2 * WIDTH];
    for (i, v) in inputs.iter_mut().enumerate() {
        *v = (i as f32 * 0.117).sin();
    }
    let mut choices = [[(0, 0.); TOP]; 2];
    let positions = [TOP + 5, 2, TOP];
    choices[1][5] = (EXPERTS - 1, 0.125);
    choices[0][2] = (13, 0.38);
    choices[1][0] = (0, 0.5);
    for layer in [0, 21, 39] {
        let experts = Experts::load(&checkpoint, layer)?;
        let mut packed = Vec::new();
        let mut params = Vec::new();
        for (slot, &i) in positions.iter().enumerate() {
            let (id, probability) = choices[i / TOP][i % TOP];
            for part in experts.parts(id) {
                packed.extend_from_slice(part);
            }
            params.extend([i as f32, slot as f32, probability]);
        }
        let weights = graph.upload("test experts", &packed);
        let mut builder = Builder {
            graph: &graph,
            checkpoint: &checkpoint,
            state: &graph.dummy,
            prefix: String::new(),
            ops: vec![],
        };
        builder.dispatch("expert_gate_up", 512, Some(&weights), [0; 4]);
        builder.dispatch("expert_down", WIDTH, Some(&weights), [0; 4]);
        graph.write(JOBS, &params);
        for (i, row) in inputs.chunks_exact(WIDTH).enumerate() {
            graph.write(i * STRIDE + MIX as usize, row);
        }
        let mut enc = graph.encoder();
        run(
            &mut enc,
            &builder.ops,
            positions.len(),
            &mut profiler,
            Stage::Routed,
            false,
        );
        let gpu = graph.read(enc, PARTS, STRIDE, TOP * WIDTH, 2, &mut profiler)?;
        let results = cpu.compute(&experts, &choices, &positions, &inputs);
        for (&i, row) in positions.iter().zip(results.chunks_exact(WIDTH)) {
            let reference = &gpu[i * WIDTH..][..WIDTH];
            let peak = reference.iter().map(|v| v.abs()).fold(0., f32::max);
            let error = reference
                .iter()
                .zip(row)
                .map(|(a, b)| {
                    assert!(a.is_finite() && b.is_finite());
                    (a - b).abs()
                })
                .fold(0., f32::max);
            eprintln!("layer {layer}, assignment {i}, peak {peak:.7}, max error {error:.8}");
            assert!(peak > 0. && error < 0.00002 * peak);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn selection_handles_ties_and_invalid_rows() -> Result<()> {
    let graph = DeviceGraph::new(crate::gpu::Gpu::open());
    let mut profiler = Profiler::new(&graph.device, &graph.queue, true);
    let checkpoint = Checkpoint::default();
    let state = storage(&graph.device, "test", 4);
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &state,
        prefix: String::new(),
        ops: vec![],
    };
    b.op("argmax", 128);
    b.dispatch("argmax", 1, None, [1, 0, 0, 0]);
    let mut logits = vec![-1.; 3 * VOCAB];
    logits[15000] = 2.;
    logits[8192] = 2.;
    logits[2 * VOCAB - 1] = 9.;
    logits[2 * VOCAB + 100] = f32::NAN;
    graph.write(graph.logits, &logits);
    let mut encoder = graph.encoder();
    run(&mut encoder, &b.ops, 3, &mut profiler, Stage::Head, false);
    let ids = graph.read(encoder, RESULT, 1, 3, 1, &mut profiler)?;
    assert_eq!(ids, [8192., (VOCAB - 1) as f32, VOCAB as f32]);
    Ok(())
}

#[test]
#[ignore = "requires Qwen4 GGUF and Vulkan"]
fn shared_gate_router_parity() -> Result<()> {
    let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), true);
    let checkpoint = Checkpoint::open(std::path::Path::new(super::DEFAULT_DIR))?;
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &graph.dummy,
        prefix: "blk.0.".into(),
        ops: vec![],
    };
    b.matrix("ffn_gate_inp", F32, 2048, EXPERTS, MIX, 0)?;
    let gate = b.tensor("ffn_gate_inp_shexp.weight", &[2048], F32)?;
    b.dispatch("project", 1, Some(&gate), [MIX, SHARED_SCALE, 2048, F32]);
    let previous = std::mem::take(&mut b.ops);
    b.router()?;
    let compact = Dispatch::compact(&graph, &b.ops);
    for row in 0..10 {
        let data: Vec<_> = (0..2048)
            .map(|j| ((row * 73 + j * 31) % 1151) as f32 / 573. - 1.)
            .collect();
        graph.write(row * STRIDE + MIX as usize, &data);
    }
    for n in [1, 2, 3, 4, 7, 8, 9] {
        graph.write(BATCH_INFO, &[n as f32, 0.]);
        let mut run = |ops: &[Dispatch]| -> Result<Vec<f32>> {
            for row in 0..=n {
                graph.write(row * STRIDE, &[f32::NAN; EXPERTS]);
                graph.write(row * STRIDE + POSITION, &[(73 + row) as f32]);
                graph.write(row * STRIDE + SHARED_SCALE as usize, &[f32::NAN]);
            }
            let mut enc = graph.encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for op in ops {
                    op.run(&mut pass, n, true);
                }
            }
            let logits = graph.read(enc, 0, STRIDE, EXPERTS + 1, n + 1, &mut profiler)?;
            let scales = graph.read(
                graph.encoder(),
                SHARED_SCALE as usize,
                STRIDE,
                1,
                n + 1,
                &mut profiler,
            )?;
            for (row, values) in logits.chunks_exact(EXPERTS + 1).enumerate() {
                assert_eq!(values[EXPERTS], (73 + row) as f32);
                assert!(values[..EXPERTS].iter().all(|v| v.is_finite() == (row < n)));
                assert_eq!(scales[row].is_finite(), row < n);
            }
            let mut out = logits[..n * (EXPERTS + 1)].to_vec();
            out.extend_from_slice(&scales[..n]);
            Ok(out)
        };
        let expected = run(&previous)?;
        assert_eq!(expected, run(&b.ops)?);
        assert_eq!(expected, run(&compact)?);
    }
    Ok(())
}

#[test]
#[ignore = "requires Qwen4 GGUF and Vulkan"]
fn stacked_qkv_parity() -> Result<()> {
    let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), true);
    let checkpoint = Checkpoint::open(std::path::Path::new(super::DEFAULT_DIR))?;
    let mut p = Profiler::new(&graph.device, &graph.queue, false);
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &graph.dummy,
        prefix: "blk.3.".into(),
        ops: vec![],
    };
    let parts = [("attn_q", 8192), ("attn_k", 512), ("attn_v", 512)];
    let mut offset = QKV;
    for &(name, rows) in &parts {
        b.matrix(name, Q8, 2048, rows, MIX, offset)?;
        offset += rows as u32;
    }
    let previous = std::mem::take(&mut b.ops);
    b.stacked_q8(QKV, &parts)?;
    for row in 0..=BATCH {
        let input: Vec<_> = (0..2048)
            .map(|i| ((row * 79 + i * 11) % 773) as f32 / 400. - 1.)
            .collect();
        graph.write(row * STRIDE + MIX as usize, &input);
    }
    for n in 1..=BATCH + 1 {
        graph.write(BATCH_INFO, &[n as f32, 0.]);
        let mut execute = |ops: &[Dispatch]| -> Result<Vec<f32>> {
            for row in 0..n {
                graph.write(row * STRIDE + QKV as usize, &[f32::NAN; 9216]);
            }
            let mut enc = graph.encoder();
            run(&mut enc, ops, n, &mut p, Stage::Attention, true);
            graph.read(enc, QKV as usize, STRIDE, 9216, n, &mut p)
        };
        let before = execute(&previous)?;
        let after = execute(&b.ops)?;
        for (i, (a, b)) in before.iter().zip(after).enumerate() {
            assert!(b.is_finite());
            assert_eq!(a.to_bits(), b.to_bits(), "rows {n} index {i}");
        }
    }
    Ok(())
}
