use super::gguf::Checkpoint;
use super::profile::{Profiler, ms};
use crate::gpu::Gpu;
use anyhow::{Result, ensure};
use std::collections::HashMap;
use std::time::Instant;
use wgpu::{util::DeviceExt, *};

mod kv;
#[cfg(test)]
mod projection_tests;
pub(super) use kv::page_storage;

pub(super) const STRIDE: usize = 131072;
/// Single sequence draft block and maximum number of physical session slots.
pub(super) const BATCH: usize = 8;
/// Maximum combined verification rows. Each sequence still owns an 8-row journal.
pub(super) const TARGET_ROWS: usize = 32;
pub(super) const VOCAB: usize = 248320;

// Above all per-token activations. Longer prompt job lists can reuse the
// output region until the final head. Verification jobs must stay below it.
pub(super) const JOBS: usize = 88000;
pub(super) const STREAM: usize = 512;
pub(super) const PLE: usize = 49152;
pub(super) const POSITION: usize = 256;
/// Batch length, first output row and routing mode (-1 wide decode, 0 scalar, 1 matrix, 2 interleaved).
pub(super) const BATCH_INFO: usize = 273;
/// (first row, length) pairs indexed by physical slot, shared with segment_first in WGSL.
pub(super) const SEGMENTS: usize = 284;
pub(super) const RESULT: usize = 96000;

pub(super) struct DeviceGraph {
    pub pages: Option<super::pages::Pool>,
    /// The host-visible tail corresponding to each target attention buffer.
    pub host_kv: HashMap<Buffer, Buffer>,
    host_layout: Option<(BindGroupLayout, Buffer)>,
    pub slot: usize,
    /// Physical slots participating in a shared pass. Zero selects the solo path.
    pub active_mask: u8,
    pub context: super::ContextPlan,
    pub kv_cache: super::KvCache,
    // Only recurrent and private KV buffers have per-slot bindings. Expert weights, routing
    // tables, projections and transient scratch stay shared across turns.
    pub session_buffers: Option<Vec<Vec<Buffer>>>,
    window: Option<std::sync::Arc<[ComputePipeline; 4]>>,
    activated: Option<std::sync::Arc<[ComputePipeline; 4]>>,
    pub fuse_decode: bool,
    pub group_decode: bool,
    #[cfg(test)]
    pub projection_modes: (bool, bool, bool),
    #[cfg(test)]
    pub disable_lookahead: bool,
    #[cfg(test)]
    pub inline_commit: bool,
    #[cfg(test)]
    pub legacy_prefill: bool,
    pub device: Device,
    pub queue: Queue,
    pub belt: Option<wgpu::util::StagingBelt>,
    pub tiled: bool,
    pub gpu_argmax: bool,
    pub gpu_routing: bool,
    pub gpu_verify_routing: bool,
    #[cfg(test)]
    pub overlap_decode: bool,
    pub verifying: bool,
    pub expert_matrices: Option<super::expert_kernel::Matrices>,
    pub expert_kernel: super::ExpertKernel,
    #[cfg(test)]
    pub disable_decode_experts: bool,
    pub scratch: Buffer,
    pub logits: usize,
    pub prefill_limit: usize,
    readback: Buffer,
    pub(super) layout: BindGroupLayout,
    pipelines: HashMap<&'static str, ComputePipeline>,
    pub(super) dummy: Buffer,
    pub(super) prompt_weights: std::sync::OnceLock<Buffer>,
}

#[derive(Clone)]
enum BatchKernel {
    Projection(ComputePipeline),
    PromptDelta(ComputePipeline),
    GreedyDelta(ComputePipeline),
}

/// Bind the shape-specific kernels once. Single-token decode and
/// prompt tiles keep their existing kernels.
#[derive(Clone)]
enum BlockProjection {
    Hyper(std::sync::Arc<[ComputePipeline; 2]>),
    Packed {
        four: Option<ComputePipeline>,
        eight: ComputePipeline,
        #[cfg(test)]
        previous: (ComputePipeline, u32),
        #[cfg(test)]
        legacy: bool,
    },
}

impl BlockProjection {
    fn select(graph: &DeviceGraph, rows: usize, args: [u32; 4]) -> Option<Self> {
        use super::gguf::{BF16, Q8};
        if !graph.short_windows() {
            return None;
        }
        match (args[2], rows, args[3]) {
            (256, 8192, Q8 | BF16) if graph.pipelines.contains_key("hyper_four") => {
                Some(Self::Hyper(std::sync::Arc::new(
                    ["hyper_four", "hyper_eight"].map(|name| graph.pipelines[name].clone()),
                )))
            }
            (4096, 2048, Q8) => Some(Self::Packed {
                four: Some(graph.pipelines["q8_4096_4"].clone()),
                eight: graph.pipelines["q8_4096_8"].clone(),
                #[cfg(test)]
                previous: (graph.pipelines["project_eight"].clone(), 1),
                #[cfg(test)]
                legacy: false,
            }),
            (2048, 8192.., Q8) if rows.is_multiple_of(2) => {
                Some(Self::Packed {
                    // At width four, the existing vocabulary head is faster.
                    four: ((args[1] as usize) < graph.logits)
                        .then(|| graph.pipelines["q8_2048_4"].clone()),
                    eight: graph.pipelines["q8_2048_8"].clone(),
                    #[cfg(test)]
                    previous: (graph.pipelines["pair_eight"].clone(), 2),
                    #[cfg(test)]
                    legacy: false,
                })
            }
            _ => None,
        }
    }

    fn launch(&self, n: usize, groups: u32) -> Option<(&ComputePipeline, u32)> {
        match self {
            Self::Hyper(p) => Some((&p[usize::from(n > 4)], groups / 4)),
            #[cfg(test)]
            Self::Packed {
                previous: (p, div),
                legacy: true,
                ..
            } => (n > 4).then_some((p, groups / div)),
            Self::Packed { four: Some(p), .. } if n == 4 => Some((p, groups / 2)),
            Self::Packed { eight, .. } if n > 4 => Some((eight, groups / 2)),
            _ => None,
        }
    }
}

/// A short uncached request can skip the whole indexer. A short cached
/// turn still builds keys so a future continuation can cross the boundary.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum IndexWork {
    Off,
    Keys,
    Select,
}

#[derive(Clone)]
pub(super) struct Dispatch {
    pub index_work: IndexWork,
    pub enabled: bool,
    pub name: &'static str,
    pipeline: ComputePipeline,
    window: Option<std::sync::Arc<[ComputePipeline; 4]>>,
    #[cfg(test)]
    original: bool,
    #[cfg(test)]
    skip_block: bool,
    block: Option<BlockProjection>,
    batch: Option<BatchKernel>,
    wide: Option<ComputePipeline>,
    eligible: bool,
    bindings: BindGroup,
    slot_bindings: Option<std::sync::Arc<[BindGroup]>>,
    // Only the six ops that actually address the paged arena need a new
    // binding on growth. Keep their existing weight and uniform handles.
    page_args: Option<std::sync::Arc<(Buffer, Buffer)>>,
    groups: u32,
    sequential: bool,
}

impl Dispatch {
    /// Use the existing expert fill bindings. Only the two dispatch sizes
    /// change, with no temporary copy list or CPU synchronization.
    #[cfg(test)]
    pub fn overlap_gate(&self, graph: &DeviceGraph, pass: &mut ComputePass<'_>, jobs: usize) {
        debug_assert_eq!(self.name, "fill_slots");
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.set_pipeline(&graph.pipelines["fill_gate_up"]);
        pass.dispatch_workgroups(128, jobs as u32, 1);
        pass.set_pipeline(&graph.pipelines["overlap_gate_up"]);
        pass.dispatch_workgroups(640, jobs as u32, 1);
    }

    pub fn rebind_pages(&mut self, graph: &DeviceGraph, state: &Buffer) {
        if let Some(args) = &self.page_args {
            self.bindings = bind_op(graph, self.name, &args.0, state, &args.1);
        }
    }

    // Dense kernels span all rows. Stateful kernels see one segment per
    // participant, including noncontiguous slot IDs after cancellations.
    pub fn run_multi(&self, pass: &mut ComputePass<'_>, n: usize, tiled: bool, mask: u8) {
        let Some(slots) = &self.slot_bindings else {
            return self.run(pass, n, tiled);
        };
        if !self.enabled {
            return;
        }
        debug_assert!(self.sequential || matches!(self.name, "draft_rope" | "draft_attention"));
        debug_assert!(n <= TARGET_ROWS);
        pass.set_pipeline(&self.pipeline);
        for (slot, bindings) in slots.iter().enumerate() {
            if mask & (1 << slot) != 0 {
                pass.set_bind_group(0, bindings, &[]);
                pass.dispatch_workgroups(
                    self.groups,
                    if self.sequential { 1 } else { n as u32 },
                    1,
                );
            }
        }
    }
    pub fn switch_session(&mut self, slot: usize) {
        if let Some(slots) = &self.slot_bindings {
            self.bindings = slots[slot].clone();
        }
    }

    /// Compile a direct decode sequence once, retaining the original bindings.
    /// These projections always use the short-window or four-row shader.
    pub fn compact(graph: &DeviceGraph, ops: &[Self]) -> Vec<Self> {
        let mut result = Vec::with_capacity(ops.len());
        let mut iter = ops.iter().peekable();
        while let Some(op) = iter.next() {
            let mut entry = op.clone();
            match (op.name, iter.peek().map(|next| next.name)) {
                ("project", Some("compress" | "shared_act")) if op.window.is_some() => {
                    entry.window = graph.activated.clone();
                    entry.batch = Some(BatchKernel::Projection(
                        graph.pipelines["activated_four"].clone(),
                    ));
                    iter.next();
                }
                ("combine_experts", Some("inject")) => {
                    entry.name = "combine_inject";
                    entry.pipeline = graph.pipelines[entry.name].clone();
                    iter.next();
                }
                _ => {}
            }
            result.push(entry);
        }
        result
    }

    /// Share the normal bindings. Each subgroup-based down workgroup writes
    /// four output columns, so only its X dimension changes.
    pub fn decode_experts(graph: &DeviceGraph, ops: &[Self]) -> Option<[Self; 2]> {
        let gate = graph.pipelines.get("decode_gate_up")?;
        debug_assert_eq!(
            (ops[0].name, ops[1].name),
            ("expert_gate_up", "expert_down")
        );
        let mut pair = [ops[0].clone(), ops[1].clone()];
        pair[0].pipeline = gate.clone();
        if let Some(down) = graph.pipelines.get("wave16_down") {
            pair[1].pipeline = down.clone();
            pair[1].groups /= 4;
        }
        Some(pair)
    }

    #[cfg(test)]
    pub fn select_window(&mut self, graph: &DeviceGraph, project: bool, delta: bool) {
        self.original = !project;
        self.select_block(graph.projection_modes);
        if self.name == "window_delta" {
            self.pipeline = graph.pipelines[if delta {
                "window_delta"
            } else {
                "verify_delta"
            }]
            .clone();
        }
    }

    #[cfg(test)]
    pub fn select_block(&mut self, (hyper, dense, packed): (bool, bool, bool)) {
        self.skip_block = match &mut self.block {
            Some(BlockProjection::Hyper(_)) => !hyper,
            Some(BlockProjection::Packed { legacy, .. }) => {
                *legacy = !packed;
                !dense
            }
            None => false,
        };
    }
    /// Verification uses the same binding layout and workgroup counts.
    pub fn verifier(&self, graph: &DeviceGraph) -> Self {
        let name = match self.name {
            "conv" => "verify_conv",
            "ple_conv" => "verify_ple",
            "delta_net" if graph.short_windows() => "window_delta",
            "delta_net" => "verify_delta",
            _ => return self.clone(),
        };
        Self {
            name,
            pipeline: graph.pipelines[name].clone(),
            batch: None,
            ..self.clone()
        }
    }

    /// Only launch the requested rows of this Q8 output shard.
    pub fn draft_rows(&self, pass: &mut ComputePass<'_>, rows: usize) {
        debug_assert!(matches!(self.name, "draft_project" | "draft_pair"));
        debug_assert!(rows <= self.groups as usize);
        if rows != 0 {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.dispatch_workgroups(
                rows as u32,
                if self.name == "draft_pair" { 1 } else { 2 },
                1,
            );
        }
    }
    #[cfg(test)]
    pub fn expert_lanes(&mut self, graph: &DeviceGraph, lanes: u32) {
        let (rows, name) = match self.name {
            "expert_gate_up" => (
                512,
                match lanes {
                    16 => "wave16_gate_up",
                    32 => "wave32_gate_up",
                    _ => self.name,
                },
            ),
            "expert_down" => (
                2048,
                match lanes {
                    16 => "wave16_down",
                    32 => "wave32_down",
                    _ => self.name,
                },
            ),
            _ => unreachable!(),
        };
        self.groups = rows / (64 / lanes);
        self.pipeline = graph.pipelines[name].clone();
    }
    pub fn run_matrix(&self, pass: &mut ComputePass<'_>, pipeline: &ComputePipeline, tiles: usize) {
        debug_assert!(matches!(self.name, "expert_gate_up" | "expert_down"));
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.dispatch_workgroups(self.groups / 32, tiles as u32, 1);
    }
    pub fn indirect(&self, pass: &mut ComputePass<'_>, buffer: &Buffer, offset: u64) {
        self.indirect_with(pass, &self.pipeline, buffer, offset);
    }
    pub fn indirect_with(
        &self,
        pass: &mut ComputePass<'_>,
        pipeline: &ComputePipeline,
        buffer: &Buffer,
        offset: u64,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.dispatch_workgroups_indirect(buffer, offset);
    }
    #[cfg(test)]
    pub(super) fn reductions(&mut self, graph: &DeviceGraph, dense: bool, experts: bool) {
        let active = match self.name {
            "project" if dense => "subgroup_project",
            "expert_gate_up" if experts => "subgroup_gate_up",
            "expert_down" if experts => "subgroup_down",
            "project" | "expert_gate_up" | "expert_down" => self.name,
            _ => return,
        };
        self.pipeline = graph.pipelines[active].clone();
    }
    pub fn select_prefill(&mut self, pipeline: Option<&ComputePipeline>) {
        if self.eligible {
            self.wide = pipeline.cloned();
        }
    }
    /// Swap only the mixer pipelines in test builds. Weight bindings, GPU
    /// routing, projection tiling and cache placement remain identical.
    #[cfg(test)]
    pub fn select_mixers(&mut self, graph: &DeviceGraph, attention: bool, recurrent: bool) {
        let (name, groups) = match self.name {
            "rope" if !attention => ("reference_rope", self.groups),
            "attention_scores" if !attention => (self.name, 0),
            "attention_scores" => (self.name, 16 * 33),
            "attention_values" if !attention => ("reference_attention", 16),
            "attention_values" => (self.name, graph.kv_cache.value_groups() as u32),
            "delta_net" if !recurrent => ("reference_delta", 32),
            "delta_net" => (self.name, 128),
            "rope" => (self.name, self.groups),
            _ => return,
        };
        self.pipeline = graph.pipelines[name].clone();
        self.groups = groups;
        self.select_prompt_delta(graph, recurrent);
    }
    #[cfg(test)]
    pub fn select_prompt_delta(&mut self, graph: &DeviceGraph, enabled: bool) {
        if self.name == "delta_net" {
            self.batch =
                enabled.then(|| BatchKernel::PromptDelta(graph.pipelines["prompt_delta"].clone()));
        }
    }
    pub fn select_route(&mut self, graph: &DeviceGraph, rank: bool, moves: bool) {
        let name = match (self.name, rank, moves) {
            #[cfg(test)]
            ("route_one", true, true) => "direct_one",
            ("route_one", true, false) => "rank_one",
            #[cfg(test)]
            ("route_one", false, true) => "pack_one",
            ("route_rows", true, _) => "direct_rows",
            #[cfg(test)]
            ("plan_window", _, true) => "direct_plan",
            #[cfg(test)]
            ("fill_slots", _, true) => "direct_fill",
            _ => self.name,
        };
        self.pipeline = graph.pipelines[name].clone();
        #[cfg(test)]
        if self.name == "fill_slots" {
            self.sequential = moves;
        }
    }
    pub fn select_greedy(&mut self, graph: &DeviceGraph, enabled: bool) {
        if self.name == "delta_net" {
            self.batch =
                enabled.then(|| BatchKernel::GreedyDelta(graph.pipelines["greedy_delta"].clone()));
        }
    }
    pub fn prompt_delta(&self, tokens: usize, tiled: bool) -> Option<&ComputePipeline> {
        match &self.batch {
            Some(BatchKernel::PromptDelta(p)) if tiled && tokens > BATCH => Some(p),
            _ => None,
        }
    }
    pub fn run(&self, pass: &mut ComputePass<'_>, tokens: usize, tiled: bool) {
        if !self.enabled {
            return;
        }
        #[cfg(test)]
        if self.groups == 0 {
            return;
        }
        #[cfg(test)]
        let use_window = !self.original;
        #[cfg(not(test))]
        let use_window = true;
        #[cfg(test)]
        let use_block = use_window && !self.skip_block;
        #[cfg(not(test))]
        let use_block = true;
        if tiled
            && use_block
            && (2..=TARGET_ROWS).contains(&tokens)
            && let Some((kernel, groups)) = self
                .block
                .as_ref()
                .and_then(|p| p.launch(tokens, self.groups))
        {
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.dispatch_workgroups(groups, tokens.div_ceil(BATCH) as u32, 1);
            return;
        }
        if tiled
            && use_window
            && (1..=4).contains(&tokens)
            && let Some(kernels) = &self.window
        {
            pass.set_pipeline(&kernels[tokens - 1]);
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.dispatch_workgroups(self.groups, 1, 1);
            return;
        }
        if tiled
            && tokens >= super::prefill::MIN_ROWS
            && let Some(wide) = &self.wide
        {
            pass.set_pipeline(wide);
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.dispatch_workgroups(
                self.groups / super::prefill::TILE as u32,
                tokens.div_ceil(super::prefill::TILE) as u32,
                1,
            );
            return;
        }
        let (pipeline, rows) = match &self.batch {
            Some(BatchKernel::Projection(p)) if tiled && tokens >= 4 => (p, tokens.div_ceil(4)),
            Some(BatchKernel::GreedyDelta(p)) if tiled && tokens == 1 => (p, 1),
            _ if self.sequential => (
                self.prompt_delta(tokens, tiled).unwrap_or(&self.pipeline),
                1,
            ),
            // The router receives the assignment count for the fill shader.
            _ if self.name == "route_rows" => (&self.pipeline, tokens / super::TOP),
            _ => (&self.pipeline, tokens),
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.dispatch_workgroups(self.groups, rows as u32, 1);
    }
}

fn binding(binding: u32, ty: BufferBindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl DeviceGraph {
    pub fn session_group(&self, state: &Buffer) -> Option<&[Buffer]> {
        self.session_buffers
            .as_ref()?
            .iter()
            .find(|states| states.contains(state))
            .map(Vec::as_slice)
    }

    pub fn session_storage(&mut self, label: &str, bytes: usize) -> Result<Buffer> {
        let count = if self.pages.is_some() {
            self.context.running_slots
        } else if self.session_buffers.is_some() {
            2
        } else {
            1
        };
        let scope = self.device.push_error_scope(ErrorFilter::OutOfMemory);
        let slots = (0..count)
            .map(|_| storage(&self.device, label, bytes))
            .collect::<Vec<_>>();
        if let Some(err) = cubecl::future::block_on(scope.pop()) {
            anyhow::bail!(
                "allocating {label} for {count} slots failed ({err}). Reduce --max-running, --context or --slots"
            );
        }
        let live = slots[0].clone();
        if let Some(groups) = &mut self.session_buffers {
            groups.push(slots);
        }
        Ok(live)
    }

    pub(super) fn fill_and_gate(&self) -> ComputePipeline {
        self.pipelines["prompt_fill_and_gate"].clone()
    }

    pub fn prompt_matrices(&self, rows: usize) -> Option<&super::expert_kernel::Matrices> {
        self.expert_matrices.as_ref().filter(|_| {
            self.expert_kernel == super::ExpertKernel::Matrix && rows >= super::prefill::MIN_ROWS
        })
    }
    pub fn grouped_prefill(&self) -> bool {
        #[cfg(test)]
        if self.legacy_prefill {
            return false;
        }
        true
    }

    pub fn new_belt(device: &Device) -> wgpu::util::StagingBelt {
        wgpu::util::StagingBelt::new(device.clone(), (super::EXPERT_BYTES * 8) as u64)
    }
    #[cfg(test)]
    pub fn new(gpu: &Gpu) -> Self {
        Self::with_short_windows(gpu, false)
    }

    pub fn short_windows(&self) -> bool {
        self.window.is_some()
    }

    #[cfg(test)]
    pub fn with_short_windows(gpu: &Gpu, enabled: bool) -> Self {
        Self::with_kv(gpu, enabled, super::KvCache::F32)
    }

    #[cfg(test)]
    pub fn with_kv(gpu: &Gpu, enabled: bool, kv_cache: super::KvCache) -> Self {
        Self::configured(
            gpu,
            enabled,
            kv_cache,
            super::ContextPlan::fixture(gpu, kv_cache, super::CONTEXT),
            false,
        )
    }

    pub fn configured(
        gpu: &Gpu,
        enabled: bool,
        kv_cache: super::KvCache,
        context: super::ContextPlan,
        pooled: bool,
    ) -> Self {
        let device = gpu.raw_device.clone();
        let queue = gpu.queue.clone();
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Qwen4 dispatch"),
            entries: &[
                binding(0, BufferBindingType::Storage { read_only: true }),
                binding(1, BufferBindingType::Storage { read_only: false }),
                binding(2, BufferBindingType::Storage { read_only: false }),
                binding(3, BufferBindingType::Uniform),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let host_layout = (context.host_attention_bytes > 0).then(|| kv::layout(&device));
        let host_pipeline = host_layout.as_ref().map(|(layout, _)| {
            device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("Qwen4 host KV"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            })
        });
        let source = concat!(
            include_str!("kernels/common.wgsl"),
            "\n",
            include_str!("kernels/core.wgsl"),
            "\n",
            include_str!("kernels/window.wgsl"),
            "\n",
            include_str!("kernels/attention.wgsl"),
            "\n",
            include_str!("kernels/qsa.wgsl"),
            "\n",
            include_str!("kernels/recovery.wgsl"),
            "\n",
            include_str!("kernels/moe.wgsl"),
            "\n",
            include_str!("kernels/expert_decode.wgsl"),
            "\n",
            include_str!("kernels/expert_overlap.wgsl"),
            "\n",
            include_str!("kernels/select.wgsl"),
            "\n",
            include_str!("kernels/draft.wgsl"),
            "\n",
            include_str!("kernels/draft_head.wgsl")
        );
        #[cfg(test)]
        let source = format!("{source}\n{}", include_str!("kernels/reference.wgsl"));
        let subgroup = if (enabled || cfg!(test)) && gpu.subgroup_reductions() {
            include_str!("kernels/subgroup.wgsl")
        } else {
            ""
        };
        let source = format!("{source}\n{subgroup}\n{}", super::delta::source());
        let scratch_layout = super::context::Scratch::new(
            context.rows,
            super::context::binding_bytes(gpu),
            if pooled { context.running_slots } else { 0 },
        );
        let table_words = scratch_layout.table_words;
        let table = if pooled { scratch_layout.words } else { 0 };
        let prefill_limit = scratch_layout.prefill;
        let logits = prefill_limit * STRIDE;
        let source = source
            .replace("KV_ACCESSORS", if host_layout.is_some() {
                include_str!("kernels/host_kv.wgsl")
            } else {
                "fn kv_load(at:u32)->u32{return kv_words[at];}\nfn kv_store(at:u32,v:u32){kv_words[at]=v;}"
            })
            .replace("KV_SPLIT_WORDS", &(if host_layout.is_some() {
                kv_cache.attention_bytes(context.gpu_rows)/4
            } else { 0 }).to_string())
            .replace("KV_SAMPLE_START", &super::pages::SAMPLE_BASE.to_string())
            .replace("KV_PACKING", &kv_cache.values_per_word().to_string())
            .replace("KV_PAGE_MAP", &table.to_string())
            .replace(
                "KV_TARGET_WORDS",
                &kv_cache.target_words(context.rows).to_string(),
            )
            .replace("QSA_CONTEXT", &context.rows.to_string())
            .replace("QSA_SCORE_OFFSET", &scratch_layout.score_base.to_string())
            .replace("QSA_SCORE_STEP", &scratch_layout.score_stride.to_string())
            .replace("DRAFT_WINDOW", &super::draft::WINDOW.to_string())
            .replace("DRAFT_KV_ROWS", &super::draft::KV_ROWS.to_string())
            .replace(
                "DRAFT_ROWS",
                &super::draft_vocab::capacity(context.tokens).to_string(),
            )
            .replace("DRAFT_HEADER", &super::draft_vocab::HEADER.to_string())
            .replace("DRAFT_SHARD", &super::draft_vocab::SHARD.to_string())
            .replace("MOVE_OFFSET", &(VOCAB + super::prompt::MOVES).to_string())
            .replace("LOGIT_OFFSET", &logits.to_string())
            .replace("JOB_OFFSET", &JOBS.to_string())
            .replace("RESULT_OFFSET", &RESULT.to_string());
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Qwen4"),
            source: ShaderSource::Wgsl(source.into()),
        });
        let routing = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Qwen4 GPU routing"),
            source: ShaderSource::Wgsl(
                concat!(
                    include_str!("kernels/route.wgsl"),
                    "\n",
                    include_str!("kernels/prompt_route.wgsl")
                )
                .replace("PROMPT_BASE", &(logits + VOCAB).to_string())
                .replace("LOGIT_OFFSET", &logits.to_string())
                .replace("PROMPT_FEEDBACK", &super::prompt::FEEDBACK.to_string())
                .replace("PROMPT_HEADERS", &super::prompt::HEADERS.to_string())
                .replace("WAVE_WORDS", &super::prompt::HEADER_WORDS.to_string())
                // The gate and up tensors use the same number of bytes.
                .replace("GATE_END", &(2 * super::cache::GATE_BYTES / 4).to_string())
                .replace("PROMPT_RANKS", &super::prompt::RANKS.to_string())
                .replace("MAX_WAVES", &super::prompt::WAVES.to_string())
                .replace("JOB_OFFSET", &JOBS.to_string())
                .replace("RESULT_OFFSET", &RESULT.to_string())
                .replace("TOKEN_STRIDE", &STRIDE.to_string())
                .replace("BATCH_INFO_OFFSET", &BATCH_INFO.to_string())
                .into(),
            ),
        });
        let mut pipelines = HashMap::new();
        for name in [
            "capture_target",
            #[cfg(test)]
            "save_input",
            #[cfg(test)]
            "restore_input",
            "draft_conv",
            "draft_silu",
            "draft_rope",
            "draft_attention",
            "draft_pack",
            "draft_pair",
            "draft_pair_full",
            "draft_walk",
            "draft_project",
            "draft_candidates",
            "route_one",
            "route_rows",
            "plan_window",
            "plan_wide",
            "fill_slots",
            "rank_prompt",
            "rank_grouped_window",
            "plan_prompt",
            "fill_prompt",
            "prompt_gate_up",
            "prompt_fill_and_gate",
            "prompt_down",
            "project_four",
            "argmax",
            "project",
            "norm",
            "compress",
            "mix_streams",
            "inject",
            "ple_gate",
            "ple_conv",
            "conv",
            "l2_norm",
            "softplus",
            #[cfg(test)]
            "reference_delta",
            #[cfg(test)]
            "probe_conv_l2",
            #[cfg(test)]
            "probe_conv_registers",
            #[cfg(test)]
            "probe_conv_local",
            #[cfg(test)]
            "reference_rope",
            #[cfg(test)]
            "reference_attention",
            "delta_net",
            "prompt_delta",
            "verify_delta",
            "verify_conv",
            "verify_ple",
            "commit_prefix",
            "delta_gate",
            "qsa_store",
            "qsa_pool",
            "qsa_query",
            "qsa_score",
            "qsa_select",
            "rope",
            "attention_scores",
            "attention_values",
            "expert_gate_up",
            "expert_down",
            "shared_act",
            "combine_experts",
            "gather_scores",
        ]
        .into_iter()
        .chain(
            [
                "window_one",
                "window_two",
                "window_three",
                "window_four",
                "q8_2048_4",
                "q8_2048_8",
                "q8_4096_4",
                "q8_4096_8",
                #[cfg(test)]
                "project_eight",
                #[cfg(test)]
                "pair_eight",
                "window_delta",
                "greedy_delta",
                "decode_gate_up",
                #[cfg(test)]
                "fill_gate_up",
                #[cfg(test)]
                "overlap_gate_up",
                "combine_inject",
                #[cfg(test)]
                "accept_prefix",
            ]
            .into_iter()
            .filter(|_| enabled),
        )
        .chain(
            [
                "subgroup_gate_up",
                "subgroup_down",
                "subgroup_project",
                "hyper_four",
                "hyper_eight",
                "wave16_gate_up",
                "wave16_down",
                "wave32_gate_up",
                "wave32_down",
            ]
            .into_iter()
            .filter(|&name| {
                !subgroup.is_empty()
                    && (cfg!(test)
                        || name == "wave16_down"
                        || enabled && name.starts_with("hyper_"))
            }),
        ) {
            let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(if kv::uses_pages(name) {
                    host_pipeline.as_ref().unwrap_or(&pipeline_layout)
                } else {
                    &pipeline_layout
                }),
                module: if matches!(
                    name,
                    "route_one"
                        | "route_rows"
                        | "plan_window"
                        | "plan_wide"
                        | "fill_slots"
                        | "rank_prompt"
                        | "rank_grouped_window"
                        | "plan_prompt"
                        | "fill_prompt"
                ) {
                    &routing
                } else {
                    &module
                },
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            });
            pipelines.insert(name, pipeline);
        }
        if enabled {
            for (label, entry, rank, moves) in [
                ("rank_one", "route_one", 1., 0.),
                ("direct_rows", "route_rows", 1., 0.),
                #[cfg(test)]
                ("direct_one", "route_one", 1., 1.),
                #[cfg(test)]
                ("direct_plan", "plan_window", 0., 1.),
                #[cfg(test)]
                ("direct_fill", "fill_slots", 0., 1.),
                #[cfg(test)]
                ("pack_one", "route_one", 0., 1.),
            ] {
                let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    module: &routing,
                    entry_point: Some(entry),
                    compilation_options: PipelineCompilationOptions {
                        constants: &[("block_rank", rank), ("pack_moves", moves)],
                        ..Default::default()
                    },
                    cache: None,
                });
                pipelines.insert(label, pipeline);
            }
        }
        let activated = enabled.then(|| {
            let compile = |name| {
                device.create_compute_pipeline(&ComputePipelineDescriptor {
                    label: Some("Qwen4 projection + activation"),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("finish_activation", 1.)],
                        ..Default::default()
                    },
                    cache: None,
                })
            };
            pipelines.insert("activated_four", compile("project_four"));
            std::sync::Arc::new(
                ["window_one", "window_two", "window_three", "window_four"].map(compile),
            )
        });
        let scratch = storage(
            &device,
            "token scratch",
            (scratch_layout.words + table_words) * 4,
        );
        let dummy = storage(&device, "unused parameter", 4);
        let readback = device.create_buffer(&BufferDescriptor {
            label: Some("host readback"),
            size: (scratch_layout.output_rows * VOCAB * 4) as u64 + Profiler::EXTRA_BYTES,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            activated,
            fuse_decode: enabled,
            group_decode: enabled,
            #[cfg(test)]
            projection_modes: (true, true, true),
            #[cfg(test)]
            disable_lookahead: false,
            #[cfg(test)]
            inline_commit: false,
            window: enabled.then(|| {
                std::sync::Arc::new(
                    ["window_one", "window_two", "window_three", "window_four"]
                        .map(|name| pipelines[name].clone()),
                )
            }),
            #[cfg(test)]
            legacy_prefill: false,
            belt: Some(Self::new_belt(&device)),
            device,
            queue,
            tiled: true,
            gpu_argmax: true,
            gpu_routing: true,
            gpu_verify_routing: true,
            #[cfg(test)]
            overlap_decode: false,
            verifying: false,
            expert_matrices: None,
            expert_kernel: super::ExpertKernel::Standard,
            #[cfg(test)]
            disable_decode_experts: false,
            scratch,
            logits,
            prefill_limit,
            readback,
            host_kv: HashMap::new(),
            host_layout,
            layout,
            pipelines,
            session_buffers: None,
            pages: pooled.then(|| {
                super::pages::Pool::new(
                    context.rows,
                    table,
                    context.running_slots,
                    scratch_layout.output_rows,
                )
            }),
            slot: 0,
            active_mask: 0,
            context,
            kv_cache,
            prompt_weights: Default::default(),
            dummy,
        }
    }
    pub fn encoder(&self) -> CommandEncoder {
        self.device.create_command_encoder(&Default::default())
    }
    pub fn write(&self, index: usize, data: &[f32]) {
        self.queue.write_buffer(
            &self.scratch,
            (index * 4) as u64,
            bytemuck::cast_slice(data),
        );
    }
    pub fn read(
        &self,
        mut encoder: CommandEncoder,
        offset: usize,
        stride: usize,
        width: usize,
        n: usize,
        profiler: &mut Profiler,
    ) -> Result<Vec<f32>> {
        for i in 0..n {
            self.stage_read(&mut encoder, offset + i * stride, i * width, width);
        }
        self.finish_read(encoder, n * width * 4, profiler)
    }

    /// The target IDs and all direct GPU routing feedback are contiguous.
    pub fn finish_decode(&self, mut encoder: CommandEncoder, bytes: u64) -> CommandBuffer {
        encoder.copy_buffer_to_buffer(&self.scratch, (RESULT * 4) as u64, &self.readback, 0, bytes);
        encoder.finish()
    }

    /// Append the expert inputs to the router scores in the same readback.
    /// Only hybrid layers require the activations on the host.
    pub fn read_hybrid(
        &self,
        mut encoder: CommandEncoder,
        mix: usize,
        n: usize,
        profiler: &mut Profiler,
    ) -> Result<Vec<f32>> {
        use super::{EXPERTS, cpu::WIDTH};
        debug_assert!(n <= BATCH);
        for i in 0..n {
            for (src, dst, len) in [
                (0, i * EXPERTS, EXPERTS),
                (mix, n * EXPERTS + i * WIDTH, WIDTH),
            ] {
                encoder.copy_buffer_to_buffer(
                    &self.scratch,
                    ((i * STRIDE + src) * 4) as u64,
                    &self.readback,
                    (dst * 4) as u64,
                    (len * 4) as u64,
                );
            }
        }
        self.finish_read(encoder, n * (EXPERTS + WIDTH) * 4, profiler)
    }

    /// Combine the final token, when present, with the whole prompt plan.
    pub fn read_prompt(
        &self,
        mut encoder: CommandEncoder,
        outputs: usize,
        len: usize,
        profiler: &mut Profiler,
    ) -> Result<Vec<f32>> {
        if outputs == 1 {
            encoder.copy_buffer_to_buffer(&self.scratch, (RESULT * 4) as u64, &self.readback, 0, 4);
        }
        encoder.copy_buffer_to_buffer(
            &self.scratch,
            ((self.logits + VOCAB + super::prompt::FEEDBACK) * 4) as u64,
            &self.readback,
            (outputs * 4) as u64,
            (len * 4) as u64,
        );
        self.finish_read(encoder, (outputs + len) * 4, profiler)
    }

    /// Record one slice of a multi-request readback before scratch is reused.
    pub fn stage_read(&self, encoder: &mut CommandEncoder, src: usize, dst: usize, words: usize) {
        encoder.copy_buffer_to_buffer(
            &self.scratch,
            (src * 4) as u64,
            &self.readback,
            (dst * 4) as u64,
            (words * 4) as u64,
        );
    }

    pub fn finish_read(
        &self,
        mut encoder: CommandEncoder,
        bytes: usize,
        profiler: &mut Profiler,
    ) -> Result<Vec<f32>> {
        let extra = profiler.resolve(&mut encoder, bytes as u64);
        let t = Instant::now();
        if extra > 0 {
            // Keep the timestamp copy after the query resolve. On Vulkan a
            // large prompt feedback copy can otherwise return the prior
            // batch's timestamps. No additional host wait or map is needed.
            let mut copy = self.encoder();
            profiler.copy_timestamps(&mut copy, &self.readback, bytes as u64, extra);
            self.queue.submit([encoder.finish(), copy.finish()]);
        } else {
            self.queue.submit([encoder.finish()]);
        }
        profiler.stats.submit_ms += ms(t);
        self.map_readback(bytes, extra, profiler)
    }

    pub fn map_readback(
        &self,
        bytes: usize,
        extra: u64,
        profiler: &mut Profiler,
    ) -> Result<Vec<f32>> {
        let t = Instant::now();
        let slice = self.readback.slice(0..bytes as u64 + extra);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(PollType::wait_indefinitely())?;
        rx.recv()??;
        let mapped = slice.get_mapped_range();
        let values = bytemuck::cast_slice(&mapped[..bytes]).to_vec();
        profiler.collect(&mapped[bytes..]);
        drop(mapped);
        self.readback.unmap();
        profiler.stats.wait_and_map_ms += ms(t);
        Ok(values)
    }
    pub fn upload(&self, name: &str, data: &[u8]) -> Buffer {
        self.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some(name),
            contents: data,
            usage: BufferUsages::STORAGE,
        })
    }
}

pub(super) fn storage(device: &Device, label: &str, bytes: usize) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: bytes as u64,
        mapped_at_creation: false,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })
}

fn bind_op(
    graph: &DeviceGraph,
    name: &str,
    weight: &Buffer,
    state: &Buffer,
    params: &Buffer,
) -> BindGroup {
    if let Some((layout, placeholder)) = &graph.host_layout
        && kv::uses_pages(name)
    {
        let host = graph.host_kv.get(state).unwrap_or(placeholder);
        let buffers = [weight, &graph.scratch, state, params, host];
        return graph.device.create_bind_group(&BindGroupDescriptor {
            label: Some(name),
            layout,
            entries: &[0, 1, 2, 3, 4].map(|binding| BindGroupEntry {
                binding,
                resource: buffers[binding as usize].as_entire_binding(),
            }),
        });
    }
    let buffers = [weight, &graph.scratch, state, params];
    graph.device.create_bind_group(&BindGroupDescriptor {
        label: Some(name),
        layout: &graph.layout,
        entries: &[0, 1, 2, 3].map(|binding| BindGroupEntry {
            binding,
            resource: buffers[binding as usize].as_entire_binding(),
        }),
    })
}

/// Bind once at load time. Each tensor has its own binding so even large
/// checkpoints can run with the portable storage-buffer size limit.
pub(super) struct Builder<'a> {
    pub graph: &'a DeviceGraph,
    pub checkpoint: &'a Checkpoint,
    pub state: &'a Buffer,
    pub prefix: String,
    pub ops: Vec<Dispatch>,
}
impl Builder<'_> {
    pub fn dispatch(
        &mut self,
        name: &'static str,
        groups: usize,
        weight: Option<&Buffer>,
        config: [u32; 4],
    ) {
        let params = self
            .graph
            .device
            .create_buffer_init(&util::BufferInitDescriptor {
                label: Some(name),
                contents: bytemuck::cast_slice(&config),
                usage: BufferUsages::UNIFORM,
            });
        let weight = weight.unwrap_or(&self.graph.dummy);
        let bind = |(slot, state): (usize, &Buffer)| {
            if slot != 0
                && self.graph.pages.is_some()
                && matches!(
                    name,
                    "conv"
                        | "ple_conv"
                        | "delta_net"
                        | "draft_rope"
                        | "draft_attention"
                        | "commit_prefix"
                )
            {
                debug_assert_eq!(config[3], 0);
                let mut per_slot = config;
                per_slot[3] = slot as u32;
                let args = self
                    .graph
                    .device
                    .create_buffer_init(&util::BufferInitDescriptor {
                        label: Some(name),
                        contents: bytemuck::cast_slice(&per_slot),
                        usage: BufferUsages::UNIFORM,
                    });
                bind_op(self.graph, name, weight, state, &args)
            } else {
                bind_op(self.graph, name, weight, state, &params)
            }
        };
        // Verification, short windows and compact schedules clone these
        // bindings along with the original operation.
        let slot_bindings: Option<std::sync::Arc<[BindGroup]>> = match name {
            "conv" | "ple_conv" | "delta_net" | "commit_prefix" | "rope" | "attention_scores"
            | "attention_values" | "draft_rope" | "draft_attention" | "qsa_store" | "qsa_pool"
            | "qsa_score" => self
                .graph
                .session_group(self.state)
                .map(|states| states.iter().enumerate().map(bind).collect()),
            _ => None,
        };
        let bindings = slot_bindings.as_ref().map_or_else(
            || bind_op(self.graph, name, weight, self.state, &params),
            |g| g[self.graph.slot].clone(),
        );
        let page_args = (self.graph.pages.is_some() && kv::uses_pages(name))
            .then(|| std::sync::Arc::new((weight.clone(), params)));
        self.ops.push(Dispatch {
            page_args,
            index_work: IndexWork::Off,
            enabled: true,
            name,
            pipeline: self.graph.pipelines[name].clone(),
            window: self
                .graph
                .window
                .as_ref()
                .filter(|_| {
                    name == "project"
                        && config[2].is_multiple_of(1024)
                        && matches!(config[3], super::gguf::Q8 | super::gguf::BF16)
                })
                .cloned(),
            #[cfg(test)]
            original: false,
            #[cfg(test)]
            skip_block: false,
            block: if name == "project" {
                BlockProjection::select(self.graph, groups, config)
            } else {
                None
            },
            wide: None,
            eligible: name == "project"
                && super::prefill::eligible(groups, config, self.graph.logits),
            batch: match name {
                "project" => Some(BatchKernel::Projection(
                    self.graph.pipelines["project_four"].clone(),
                )),
                "delta_net" => Some(BatchKernel::PromptDelta(
                    self.graph.pipelines["prompt_delta"].clone(),
                )),
                _ => None,
            },
            bindings,
            slot_bindings,
            groups: groups as u32,
            sequential: matches!(
                name,
                "route_one"
                    | "plan_window"
                    | "plan_wide"
                    | "plan_prompt"
                    | "conv"
                    | "ple_conv"
                    | "delta_net"
                    | "prompt_delta"
                    | "verify_delta"
                    | "window_delta"
                    | "greedy_delta"
                    | "verify_conv"
                    | "verify_ple"
                    | "commit_prefix"
                    | "probe_conv_l2"
                    | "probe_conv_registers"
                    | "probe_conv_local"
                    | "reference_delta"
            ),
        });
    }
    pub fn op(&mut self, name: &'static str, groups: usize) {
        self.dispatch(name, groups, None, [0; 4]);
    }
    pub fn tensor(&self, key: &str, shape: &[usize], kind: u32) -> Result<Buffer> {
        let name = format!("{}{key}", self.prefix);
        let data = self.checkpoint.data(&name, shape, kind)?;
        ensure!(
            data.len() <= self.graph.device.limits().max_storage_buffer_binding_size as usize,
            "{name} too large"
        );
        Ok(self.graph.upload(&name, data))
    }
    pub fn matrix(
        &mut self,
        name: &str,
        kind: u32,
        cols: usize,
        rows: usize,
        src: u32,
        dst: u32,
    ) -> Result<()> {
        let buffer = self.tensor(&format!("{name}.weight"), &[cols, rows], kind)?;
        self.dispatch(
            "project",
            rows,
            Some(&buffer),
            [src, dst, cols as u32, kind],
        );
        Ok(())
    }
}
