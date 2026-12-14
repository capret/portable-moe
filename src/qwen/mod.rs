//! Native Qwen text inference on wgpu.
mod adaptive;
#[cfg(test)]
mod bench;
mod budget;
pub mod dense;
mod tiers;
pub use adaptive::CacheRuntime;
pub use budget::{CachePlan, SlotCount};
mod cache;
mod context;
pub use context::{Concurrency, ContextPlan, ContextSize};
mod cpu;
mod delta;
pub use cache::CachePolicy;
mod device;
mod draft;
mod draft_vocab;
mod embedding;
pub use draft_vocab::DraftVocab;
mod expert_kernel;
pub use draft::{DRAFT_DIR, DraftHead};
pub use expert_kernel::ExpertKernel;
mod generate;
mod gguf;
mod kv;
mod pages;
pub use kv::KvCache;
pub use pages::{ElasticStats, MigrationStats, PoolStats, PrefixStats};
mod layer;
mod layout;
pub use layout::CacheLayout;
mod prefill;
pub use prefill::PrefillKernel;
#[cfg(test)]
mod mixer_tests;
mod profile;
mod prompt;
#[cfg(test)]
mod qsa_tests;
#[cfg(test)]
mod qwen35_tests;
mod recording;
pub use prompt::PrefillRouting;
mod routing;
mod session;
pub use session::valid_session_id;
mod speculation;
mod staging;
mod target_rows;
pub use profile::{GpuTimings, Profile, Timings};
use profile::{Profiler, ms};
pub use speculation::{AutoDraftStats, DraftMode, VerifyWindow};
use std::time::Instant;
pub use target_rows::{AutoRowStats, RowPhase, RowTrial, TargetRows};
mod tokenizer;
pub use generate::{Admission, LayerStats, Report};
/// Default per conversation, including the template and requested answer.
pub const CONTEXT: usize = 8192;
const _: () = assert!(CONTEXT.is_multiple_of(64));

#[test]
#[ignore = "requires a Vulkan GPU"]
fn shader_validation() {
    let _graph = device::DeviceGraph::new(crate::gpu::Gpu::open());
}
#[cfg(test)]
use crate::gpu::Gpu;
use anyhow::{Result, ensure};
use cache::{EXPERT_BYTES, EXPERTS, TOP};
use device::{BATCH, DeviceGraph};
use gguf::Checkpoint;
use layer::{Head, Layer};
use std::path::Path;
use tokenizer::Tokenizer;

pub const DEFAULT_DIR: &str = crate::models::Model::Qwen4.default_dir();

/// A validated, memory-mapped GGUF. Open once, then choose the executor
/// from the actual model metadata. The checkpoint must stay immutable.
pub struct NativeCheckpoint(Checkpoint);

impl NativeCheckpoint {
    pub fn open(path: &Path) -> Result<Self> {
        Checkpoint::open(path).map(Self)
    }

    pub fn model(&self) -> crate::models::Model {
        self.0.model
    }

    pub fn load_moe(self, options: LoadOptions) -> Result<LoadedEngine> {
        Engine::load_inner(self.0, options, false, Concurrency::Single)
    }
}

/// Read checkpoint identity and file size without opening a GPU or
/// uploading tensors. Mappings are released before this function returns.
pub fn inspect_checkpoint(path: &Path) -> Result<(crate::models::Model, u64)> {
    let checkpoint = Checkpoint::open(path)?;
    Ok((checkpoint.model, checkpoint.file_bytes()))
}
pub const DEFAULT_SLOTS: usize = 64;
pub const LAYERS: usize = 40;
/// The device may impose a lower per-binding limit.
pub const MAX_PREFILL: usize = 768;
/// Upper bound before applying device and concurrency limits.
pub const MAX_TARGET_ROWS: usize = device::TARGET_ROWS;

#[derive(Clone, Copy, Default)]
pub struct LoadOptions {
    pub context: ContextSize,
    pub kv_cache: KvCache,
    /// Aggregate host-visible allowance for target pages and their sparse index.
    pub kv_host_mib: u32,
    pub slots: SlotCount,
    pub reserve_mib: Option<u32>,
    /// Packed expert-bank and streaming cache payload, excluding KV and OS pages.
    pub expert_host_mib: Option<u32>,
    pub cache_layout: CacheLayout,
    pub prefill_kernel: PrefillKernel,
    pub expert_kernel: ExpertKernel,
    /// Enable short projections, single-row and verification DeltaNet kernels,
    /// blockwise expert ranking and compact GPU decode scheduling.
    pub short_windows: bool,
    pub gpu_layers: usize,
    pub dflash: bool,
    pub draft_head: DraftHead,
}

pub struct LoadedEngine {
    pub engine: Engine,
    pub cache_plan: CachePlan,
    pub bank_ms: f64,
}

pub struct Engine {
    turns: Vec<Option<generate::Turn>>,
    graph: DeviceGraph,
    profiler: Profiler,
    weights: Checkpoint,
    tokenizer: Tokenizer,
    layers: Vec<Layer>,
    head: Head,
    expand_prompt: device::Dispatch,
    prefill_batch: usize,
    prefill_kernel: PrefillKernel,
    prefill_routing: PrefillRouting,
    gpu_layers: usize,
    tier_limit: Option<usize>,
    adaptive: Option<adaptive::Controller>,
    cpu_expert_layers: usize,
    cpu: Option<cpu::CpuExperts>,
    cache_layout: CacheLayout,
    sessions: session::Sessions,
    drafter: Option<draft::DFlash>,
    draft_vocab: DraftVocab,
    verify_window: VerifyWindow,
    #[cfg(test)]
    snapshots: bool,
}
impl Engine {
    pub fn checkpoint_bytes(&self) -> u64 {
        self.weights.file_bytes()
    }
    pub fn model(&self) -> crate::models::Model {
        self.weights.model
    }
    pub fn load(dir: &Path, capacity: usize) -> Result<Self> {
        Self::load_with_prefill(dir, capacity, PrefillKernel::Standard)
    }
    pub fn load_with_prefill(dir: &Path, capacity: usize, mode: PrefillKernel) -> Result<Self> {
        Self::load_with_layout(dir, capacity, mode, CacheLayout::Uniform)
    }
    pub fn load_with_layout(
        dir: &Path,
        capacity: usize,
        mode: PrefillKernel,
        cache_layout: CacheLayout,
    ) -> Result<Self> {
        Self::load_with_kernels(dir, capacity, mode, cache_layout, ExpertKernel::Standard)
    }
    pub fn load_with_kernels(
        dir: &Path,
        capacity: usize,
        mode: PrefillKernel,
        cache_layout: CacheLayout,
        expert_kernel: ExpertKernel,
    ) -> Result<Self> {
        Ok(Self::load_configured(
            dir,
            LoadOptions {
                slots: SlotCount::Fixed(capacity),
                prefill_kernel: mode,
                cache_layout,
                expert_kernel,
                ..Default::default()
            },
        )?
        .engine)
    }

    /// Include the requested drafter and host-visible banks in the observed
    /// working set before spending the remaining VRAM on expert residency.
    pub fn load_configured(dir: &Path, options: LoadOptions) -> Result<LoadedEngine> {
        NativeCheckpoint::open(dir)?.load_moe(options)
    }

    /// Reserve two independent sets of sequence buffers for alternating chat
    /// turns. Weight storage and the physical expert cache are shared.
    pub fn load_for_chat(dir: &Path, options: LoadOptions) -> Result<LoadedEngine> {
        Self::load_inner(Checkpoint::open(dir)?, options, true, Concurrency::Single)
    }

    /// Two independently scheduled conversations sharing one context's worth
    /// of physical attention pages. Drive this engine with admit and tick.
    pub fn load_continuous(dir: &Path, options: LoadOptions) -> Result<LoadedEngine> {
        Self::load_batched(dir, options, Concurrency::Fixed(2))
    }

    /// Auto can resolve to a single paged slot on a constrained adapter.
    pub fn load_batched(
        dir: &Path,
        options: LoadOptions,
        mode: Concurrency,
    ) -> Result<LoadedEngine> {
        ensure!(
            mode != Concurrency::Single,
            "use load_for_chat for single-request execution"
        );
        Self::load_inner(Checkpoint::open(dir)?, options, true, mode)
    }

    fn load_inner(
        mut weights: Checkpoint,
        options: LoadOptions,
        multiple: bool,
        mode_slots: Concurrency,
    ) -> Result<LoadedEngine> {
        ensure!(
            weights.model.is_moe(),
            "{} uses the dense executor. Run portable-moe native --dir with this checkpoint",
            weights.model.name()
        );
        let LoadOptions {
            context: _,
            kv_host_mib: _,
            kv_cache,
            slots,
            reserve_mib,
            expert_host_mib,
            prefill_kernel: mode,
            cache_layout,
            expert_kernel,
            short_windows,
            gpu_layers,
            dflash,
            draft_head,
        } = options;
        ensure!(
            dflash || draft_head == DraftHead::Separate,
            "draft scoring requires DFlash 2"
        );
        slots.validate(cache_layout, reserve_mib)?;
        ensure!(
            gpu_layers <= LAYERS,
            "expected 0 to {LAYERS} GPU routing layers"
        );
        // The device feature set is fixed by the first use of the shared GPU.
        let gpu = if expert_kernel == ExpertKernel::Matrix {
            PrefillKernel::Matrix.gpu()?
        } else {
            mode.gpu()?
        };
        ensure!(
            !dflash || weights.model.supports_dflash(),
            "this DFlash checkpoint requires Qwen4-35B-A3B"
        );
        let pooled = mode_slots != Concurrency::Single;
        let context = ContextPlan::for_load(gpu, &weights, options, multiple, mode_slots)?;
        let mut graph =
            DeviceGraph::for_model(gpu, short_windows, kv_cache, context, pooled, weights.model);
        if multiple {
            graph.session_buffers = Some(Default::default());
        }
        if expert_kernel == ExpertKernel::Matrix {
            graph.expert_matrices = Some(expert_kernel::Matrices::compile(&graph)?);
            graph.expert_kernel = expert_kernel;
        }
        let pipeline = mode.compile(&graph)?;
        if mode == PrefillKernel::Matrix {
            graph.panel = Some(prefill::Panel::new(&graph)?);
        }
        let tokenizer = Tokenizer::new(&mut weights, context.tokens)?;
        let layers = (0..LAYERS)
            .map(|i| Layer::load_dense(&mut graph, &weights, i))
            .collect::<Result<Vec<_>>>()?;
        let head = Head::load(&graph, &weights, &layers[0].state)?;
        let expand_prompt = embedding::build(&graph, &weights, &layers[0].state);
        let mut engine = Self {
            expand_prompt,
            turns: (0..context.running_slots).map(|_| None).collect(),
            prefill_batch: graph.prefill_limit,
            prefill_kernel: PrefillKernel::Standard,
            prefill_routing: PrefillRouting::default(),
            gpu_layers: 0,
            tier_limit: None,
            adaptive: None,
            cpu_expert_layers: 0,
            cpu: None,
            cache_layout,
            profiler: Profiler::new(&graph.device, &graph.queue, false),
            graph,
            weights,
            tokenizer,
            layers,
            head,
            sessions: Default::default(),
            drafter: None,
            draft_vocab: DraftVocab::default(),
            verify_window: VerifyWindow::default(),
            #[cfg(test)]
            snapshots: false,
        };
        if pooled && context.host_attention_bytes > 0 && engine.model().supports_kv_migration() {
            engine.set_kv_migration(true)?;
        }
        if dflash {
            engine.enable_dflash(Path::new(DRAFT_DIR))?;
        }
        if pooled {
            engine
                .sessions
                .cursors
                .resize_with(context.running_slots, Default::default);
        }
        if let Some(pairs) = &engine.graph.session_buffers {
            // Materialize private state for all slots before probing the auto cache budget.
            let mut encoder = engine.graph.encoder();
            for buffer in pairs.iter().flatten() {
                encoder.clear_buffer(buffer, 0, None);
            }
            engine.graph.queue.submit([encoder.finish()]);
        }
        let start = Instant::now();
        // Fully resident layers use identity slots and need no host bank.
        let limits = engine.graph.device.limits();
        let widths = engine.weights.widths;
        let bank_support = engine
            .graph
            .device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
            && limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size)
                >= (0..gpu_layers).map(|i| widths.bank(i)).max().unwrap_or(0);
        // With a bounded host tier we can stream on adapters without mapped banks.
        let requested = if expert_host_mib.is_some() && !bank_support {
            0
        } else {
            gpu_layers
        };
        let placement =
            layout::Placement::new(cache_layout, requested, expert_host_mib).with_widths(widths);
        let planned = placement.capacities(slots.minimum())?;
        let initial_routed = widths.prefix(requested, &planned, expert_host_mib);
        // Leave room for all pages plus one layer during a grow-and-copy.
        let future = if pooled {
            context.attention_reserve_bytes
        } else {
            0
        };
        let banks = if initial_routed > 0
            && slots.automatic()
            && budget::defer_banks(
                slots,
                gpu.discrete(),
                gpu.memory_budget(),
                reserve_mib,
                future,
                widths.total(),
            ) {
            Vec::new()
        } else {
            engine.load_banks(initial_routed, &planned)?
        };
        let bank_ms = ms(start);
        // On integrated adapters, charge unallocated streaming storage against
        // the same heap as the device. The already bound banks are in the probe.
        let future = if !gpu.discrete() && expert_host_mib.is_some() {
            let host = (u64::from(expert_host_mib.unwrap_or_default()) << 20).min(widths.total());
            let bound = banks
                .iter()
                .filter(|b| **b != engine.graph.dummy)
                .map(|b| b.size())
                .sum::<u64>();
            future + host.saturating_sub(bound)
        } else {
            future
        };
        if dflash && draft_head != DraftHead::Separate {
            // The optional selector must leave the minimum expert cache,
            // unbacked pages and user-requested reserve available.
            let reserve = if slots.automatic() {
                u64::from(slots.reserve(reserve_mib, gpu.memory_budget())) << 20
            } else {
                0
            };
            let experts = widths.pool_bytes(&planned);
            engine.configure_draft_head(draft_head, experts + reserve + future)?;
        }
        let (mut cache_plan, pools) = budget::allocate(gpu, placement, slots, reserve_mib, future)?;
        for (layer, pool) in engine.layers.iter_mut().zip(pools) {
            layer.bind_pool(&engine.graph, &engine.weights, pool);
        }
        let start = Instant::now();
        let actual = std::array::from_fn(|i| engine.layers[i].cache.capacity());
        let gpu_layers = widths.prefix(requested, &actual, expert_host_mib);
        let mut banks = banks;
        banks.truncate(gpu_layers);
        // Release redundant banks before reusing their allowance further down the stack.
        for (i, bank) in banks.iter_mut().enumerate() {
            if actual[i] == EXPERTS {
                *bank = engine.graph.dummy.clone();
            }
        }
        for (i, &capacity) in actual.iter().enumerate().take(gpu_layers).skip(banks.len()) {
            banks.push(if capacity == EXPERTS {
                engine.graph.dummy.clone()
            } else {
                let bank = routing::Router::load_bank(&engine.graph, &engine.weights, i)?;
                engine.weights.release_views()?;
                bank
            });
        }
        for (index, bank) in banks.iter_mut().enumerate() {
            let layer = &mut engine.layers[index];
            if layer.cache.capacity() == EXPERTS {
                *bank = engine.graph.dummy.clone();
                routing::Router::load_resident(&engine.graph, &engine.weights, index, &layer.pool)?;
                layer.cache.mark_resident();
                engine.weights.release_views()?;
                cache_plan.resident_layers += 1;
            } else {
                ensure!(
                    *bank != engine.graph.dummy,
                    "missing expert bank for layer {index}"
                );
                cache_plan.host_bank_bytes += bank.size();
            }
        }
        cache_plan.expert_host_mib = expert_host_mib;
        cache_plan.gpu_route_layers = gpu_layers;
        engine.tier_limit = expert_host_mib.map(|_| gpu_layers);
        for (layer, n) in engine.layers.iter_mut().zip(widths.split(
            expert_host_mib,
            cache_plan.host_bank_bytes,
            gpu_layers,
        )) {
            layer.stream = tiers::StreamCache::new(n);
            cache_plan.stream_cache_bytes += (n * layer.cache.stride) as u64;
        }
        if slots == SlotCount::Adaptive {
            engine.adaptive = Some(adaptive::Controller::new(
                &cache_plan,
                actual,
                cache_layout,
                future,
                widths,
            )?);
        }
        let bank_ms = bank_ms + ms(start);
        engine.bind_banks(gpu_layers, banks);
        engine.use_prefill(mode, pipeline.as_ref());
        Ok(LoadedEngine {
            engine,
            cache_plan,
            bank_ms,
        })
    }

    /// Changing the verification length leaves the committed prefix valid.
    pub fn set_verify_window(&mut self, window: VerifyWindow) -> Result<()> {
        ensure!(
            window == VerifyWindow::Full || self.drafter.is_some(),
            "adaptive verification requires DFlash 2"
        );
        self.verify_window = window;
        Ok(())
    }

    /// Enable GPU routing for the first `count` layers. Each layer needs
    /// a host-visible bank sized to that layer’s packed expert format in addition to the VRAM cache.
    pub fn set_gpu_layers(&mut self, count: usize) -> Result<()> {
        ensure!(count <= LAYERS, "expected 0 to {LAYERS} GPU routing layers");
        ensure!(
            self.tier_limit.is_none_or(|limit| count <= limit),
            "additional GPU banks would exceed tier placement"
        );
        let planned = std::array::from_fn(|i| {
            if self.layers[i].cache.permanent() {
                EXPERTS
            } else {
                0
            }
        });
        let banks = self.load_banks(count, &planned)?;
        self.bind_banks(count, banks);
        Ok(())
    }

    fn load_banks(&mut self, count: usize, planned: &[usize; LAYERS]) -> Result<Vec<wgpu::Buffer>> {
        let mut banks = Vec::new();
        if count > self.gpu_layers {
            self.weights.release_views()?;
            for (index, &capacity) in planned.iter().enumerate().take(count).skip(self.gpu_layers) {
                if capacity == EXPERTS {
                    banks.push(self.graph.dummy.clone());
                    continue;
                }
                banks.push(routing::Router::load_bank(
                    &self.graph,
                    &self.weights,
                    index,
                )?);
                if (index + 1) % 4 == 0 || index + 1 == count {
                    self.weights.release_views()?;
                }
            }
        }
        Ok(banks)
    }

    fn bind_banks(&mut self, count: usize, banks: Vec<wgpu::Buffer>) {
        for (index, bank) in (self.gpu_layers..count).zip(banks) {
            let layer = &mut self.layers[index];
            layer.router = Some(routing::Router::bind(
                &self.graph,
                &self.weights,
                index,
                &layer.pool,
                bank,
            ));
        }
        for layer in &mut self.layers[count..] {
            layer.router = None;
        }
        self.gpu_layers = count;
    }

    /// Enable hybrid decode on the last N layers. Packed banks stay available
    /// for prompt routing and uploads. Zero restores the normal decode path.
    pub fn set_cpu_expert_layers(&mut self, count: usize) -> Result<()> {
        ensure!(count <= LAYERS, "expected 0 to {LAYERS} CPU expert layers");
        if count > 0 && self.cpu.is_none() {
            self.cpu = Some(cpu::CpuExperts::new()?);
        }
        // Each session checks the arithmetic used for its own prefix.
        self.cpu_expert_layers = count;
        Ok(())
    }

    /// Change the expert eviction policy without reallocating resident weights.
    pub fn set_cache_policy(&mut self, policy: CachePolicy) {
        for layer in &mut self.layers {
            layer.cache.set_policy(policy);
        }
    }

    /// Enable additional GPU query writes and return stage times with each report.
    pub fn set_profiling(&mut self, enabled: bool) {
        self.profiler = Profiler::new(&self.graph.device, &self.graph.queue, enabled);
    }

    /// Report host timings while preserving pass grouping and recording ahead.
    pub fn set_host_profiling(&mut self) {
        self.profiler = Profiler::host();
    }

    pub fn context_plan(&self) -> ContextPlan {
        self.graph.context
    }

    pub fn kv_bytes_per_session(&self) -> usize {
        self.graph
            .kv_cache
            .bytes_for_rows(self.graph.context.rows, self.drafter.is_some())
    }

    pub fn prefill_batch(&self) -> usize {
        self.prefill_batch
    }

    /// Apply to subsequent prompt chunks, preserving current residency.
    pub fn set_prefill_routing(&mut self, mode: PrefillRouting) {
        self.prefill_routing = mode;
    }

    /// Limits only the prompt chunk length. The independent verification
    /// window is capped at eight tokens including its anchor.
    pub fn set_prefill_batch(&mut self, n: usize) -> Result<()> {
        let limit = self.graph.prefill_limit;
        ensure!(
            (1..=limit).contains(&n),
            "prefill batch must be 1 to {limit}"
        );
        self.prefill_batch = n;
        Ok(())
    }
    fn reset(&mut self, reuse: bool) {
        let mut encoder = self.graph.encoder();
        for layer in &mut self.layers {
            if !reuse && (self.graph.pages.is_none() || layer.index % 4 != 3) {
                layer.clear_state(&mut encoder);
                if let Some(host) = self.graph.host_kv.get(&layer.state) {
                    encoder.clear_buffer(host, 0, None);
                }
            }
            layer.cache.begin_request(reuse);
            layer.latest.clear();
        }
        self.graph.queue.submit([encoder.finish()]);
    }

    #[cfg(test)]
    fn batch(
        &mut self,
        tokens: &[u32],
        start: usize,
        n: usize,
        outputs: usize,
    ) -> Result<Vec<u32>> {
        self.batch_with_progress(tokens, start, n, outputs, None, |_, _| true)
    }

    fn batch_with_progress(
        &mut self,
        tokens: &[u32],
        start: usize,
        n: usize,
        outputs: usize,
        lookahead: Option<&mut recording::Lookahead>,
        mut progress: impl FnMut(&Self, usize) -> bool,
    ) -> Result<Vec<u32>> {
        ensure!(
            n > 0
                && n <= self.graph.prefill_limit
                && outputs <= BATCH
                && outputs <= n
                && start + n <= tokens.len()
                && start + n <= self.graph.context.tokens,
            "invalid batch"
        );
        self.write_rows(tokens, start, n, 0, self.graph.slot)?;
        self.run_batch(tokens, start, n, outputs, lookahead, &mut progress)
    }

    fn write_rows(
        &mut self,
        tokens: &[u32],
        start: usize,
        n: usize,
        offset: usize,
        slot: usize,
    ) -> Result<()> {
        let start_embedding = Instant::now();
        if self.graph.pages.is_some() {
            self.map_rows(slot, start + n)?;
            self.graph
                .write(device::SEGMENTS + slot * 2, &[offset as f32, n as f32]);
        }
        let phase = self
            .graph
            .pages
            .as_ref()
            .filter(|_| self.graph.context.host_attention_bytes != 0)
            .map_or(0, |pool| pool.sample_phase(slot));
        embedding::upload(
            &self.graph,
            &self.weights,
            offset,
            tokens,
            start..start + n,
            slot,
            phase,
        )?;
        self.profiler.stats.embedding_ms += ms(start_embedding);
        Ok(())
    }

    fn run_batch(
        &mut self,
        _tokens: &[u32],
        _start: usize,
        n: usize,
        outputs: usize,
        lookahead: Option<&mut recording::Lookahead>,
        progress: &mut impl FnMut(&Self, usize) -> bool,
    ) -> Result<Vec<u32>> {
        self.profiler.stats.batches += 1;
        self.profiler.stats.tokens += n as u64;
        let wide = self.graph.active_mask != 0 && n > BATCH;
        let mode = if wide {
            -1.
        } else {
            self.graph
                .prompt_matrices(n)
                .map_or(0., |p| if p.overlap.is_some() { 2. } else { 1. })
        };
        let header = [n as f32, (n - outputs) as f32, mode];
        let header = header.as_slice();
        #[cfg(test)]
        let mut extended = [0.; BATCH + 2];
        #[cfg(test)]
        let header = if self.graph.inline_commit && self.graph.verifying {
            extended[..3].copy_from_slice(header);
            for (word, &proposal) in extended[3..]
                .iter_mut()
                .zip(&_tokens[_start + 1.._start + n])
            {
                *word = proposal as f32;
            }
            &extended[..2 + n]
        } else {
            header
        };
        self.graph.write(device::BATCH_INFO, header);
        // The profiled layout can route a full verification window in at
        // most two waves. Keep the small uniform cache fallback unchanged.
        let budget = if self.cache_layout != CacheLayout::Uniform {
            DEFAULT_SLOTS
        } else {
            // Elastic layers may have unequal capacity even in uniform mode.
            self.layers
                .iter()
                .map(|l| l.cache.capacity())
                .min()
                .unwrap()
        };
        let all_matrix_layers = (self.gpu_layers == LAYERS
            || (self.gpu_layers > 0 && self.tier_limit.is_some()))
            && self.graph.prompt_matrices(n).is_some();
        // Permanent pools use the parallel prompt planner even for a short
        // last chunk. Keep the conservative threshold on streaming layers.
        let resident = all_matrix_layers
            && n < 512
            && self.gpu_layers == LAYERS
            && self.layers.iter().all(|l| l.cache.permanent());
        let prompt = outputs <= 1
            && self
                .prefill_routing
                .eligible(n, budget, all_matrix_layers, resident);
        // Wide verification can use multiple waves where the layer's cache
        // cannot hold all top-eight assignments at once.
        let predict = n == outputs
            && (n == 1
                || (self.graph.gpu_verify_routing
                    && if wide {
                        budget >= prompt::MIN_SLOTS
                    } else {
                        n * TOP <= budget
                    }));
        let hybrid_start = if self.layers[0].cache.decoding() && n <= BATCH {
            LAYERS - self.cpu_expert_layers
        } else {
            LAYERS
        };
        let routed = if self.graph.gpu_argmax && self.graph.gpu_routing && (prompt || predict) {
            self.gpu_layers.min(hybrid_start)
        } else {
            0
        };
        if routed > 0 && (wide || prompt) {
            let t = Instant::now();
            prompt::prepare(&self.graph, &self.layers[..routed], n);
            self.profiler.stats.routing_ms += ms(t);
            if wide {
                self.profiler.stats.gpu_verify_batches += 1;
                self.profiler.stats.gpu_verify_rows += n as u64;
            } else {
                self.profiler.stats.gpu_prompt_batches += 1;
                self.profiler.stats.gpu_prompt_rows += n as u64;
            }
        } else if routed > 0 {
            let t = Instant::now();
            if n > 1 {
                self.profiler.stats.gpu_verify_batches += 1;
                self.profiler.stats.gpu_verify_rows += n as u64;
            }
            // Identity slots need no upload. Keep the original layer offsets
            // for mixed plans and trim any fully resident suffix.
            let map_layers = self.layers[..routed]
                .iter()
                .rposition(|layer| !layer.cache.permanent())
                .map_or(0, |i| i + 1);
            let mut maps = vec![0.; cache::MAP_LEN * map_layers];
            for (layer, map) in self
                .layers
                .iter()
                .zip(maps.chunks_exact_mut(cache::MAP_LEN))
            {
                if !layer.cache.permanent() && layer.cache.fits_window(n) {
                    layer.cache.routing_map(map, n);
                }
            }
            if self.cache_layout != CacheLayout::Uniform && n * TOP > layout::MIN_POOL {
                prompt::prepare_small(&self.graph, &self.layers[..routed], n);
            }
            if !maps.is_empty() {
                self.graph.write(routing::MAP_START, &maps);
            }
            self.profiler.stats.routing_ms += ms(t);
        }
        let result = if let Some(commands) = lookahead
            && n == outputs
            && self.can_record_ahead(n, routed)
        {
            self.forward_recorded(n, commands)
        } else {
            self.forward_layers(n, outputs, routed, hybrid_start, progress)
        };
        if result.is_err() {
            // Device fills may have run without returning their slot assignments.
            for layer in &mut self.layers[..routed] {
                layer.cache.invalidate();
            }
        }
        result
    }

    fn forward_layers(
        &mut self,
        n: usize,
        outputs: usize,
        routed: usize,
        hybrid_start: usize,
        progress: &mut impl FnMut(&Self, usize) -> bool,
    ) -> Result<Vec<u32>> {
        let mut encoder = self.graph.encoder();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.expand_prompt.run(&mut pass, n, false);
        }
        // Keep separate passes for stage timestamps. A grouped decode
        // still executes the same ordered dispatches and memory dependencies.
        let group = self.graph.group_decode
            && self.graph.tiled
            && (n <= BATCH || self.graph.active_mask != 0)
            && self.layers[0].cache.decoding()
            && !self.profiler.has_gpu_timers();
        let overlap =
            n >= 128 && routed == LAYERS && self.layers.iter().all(|layer| layer.cache.permanent());
        let mut pending = None;
        let mut index = 0;
        while index < self.layers.len() {
            if group && index < routed && self.layers[index].cache.fits_window(n) {
                let start = Instant::now();
                let first = index;
                let mut pass = encoder.begin_compute_pass(&Default::default());
                while index < routed && self.layers[index].cache.fits_window(n) {
                    self.profiler.stats.fused_dispatches +=
                        self.layers[index].record_direct(&self.graph, &mut pass, n);
                    index += 1;
                }
                drop(pass);
                self.profiler.stats.recording_ms += ms(start);
                self.profiler.stats.saved_compute_passes += ((index - first) * 4 - 1) as u64;
                continue;
            }
            encoder = self.layers[index].forward(
                &mut self.graph,
                &self.weights,
                n,
                if index < routed {
                    layer::Routing::Gpu
                } else if index >= hybrid_start {
                    layer::Routing::Hybrid(self.cpu.as_ref().expect("hybrid workers"))
                } else {
                    layer::Routing::Host
                },
                encoder,
                &mut self.profiler,
            )?;
            // Keep cancellation responsive on long prompts and bound command
            // buffer duration. These fences transfer no data to the host.
            if n >= 128 && index + 1 < routed && (index + 1) % 8 == 0 {
                let t = Instant::now();
                let submitted = self.graph.queue.submit([encoder.finish()]);
                self.profiler.stats.submit_ms += ms(t);
                // A permanent pool cannot be evicted while the next group
                // is being recorded. Bound the queue to two groups and wait
                // on the older submission. The last readback drains both.
                let fence = if overlap {
                    pending.replace(submitted)
                } else {
                    Some(submitted)
                };
                if let Some(index) = fence {
                    let t = Instant::now();
                    self.graph.device.poll(wgpu::PollType::Wait {
                        submission_index: Some(index),
                        timeout: None,
                    })?;
                    self.profiler.stats.wait_and_map_ms += ms(t);
                    self.profiler.stats.prompt_fences += 1;
                }
                encoder = self.graph.encoder();
            }
            // Large prefill batches can span seconds. Flush any queued work
            // before dropping a cancelled cursor so the cache remains valid.
            if n > BATCH && index % 2 == 1 && !progress(self, index + 1) {
                self.graph.queue.submit([encoder.finish()]);
                for layer in &mut self.layers[..routed.min(index + 1)] {
                    layer.cache.invalidate();
                }
                return Ok(vec![]);
            }
            index += 1;
        }
        if self
            .sessions
            .drafting(self.graph.slot, self.graph.active_mask)
            && let Some(drafter) = &self.drafter
        {
            drafter.record_context(&mut encoder, n, self.graph.active_mask);
        }
        if outputs == 0 {
            if n > BATCH && routed > 0 {
                self.profiler.stats.result_readbacks += 1;
                return prompt::finish(
                    &self.graph,
                    encoder,
                    &mut self.layers[..routed],
                    n,
                    0,
                    &mut self.profiler,
                );
            }
            let t = Instant::now();
            self.graph.queue.submit([encoder.finish()]);
            self.profiler.stats.submit_ms += ms(t);
            Ok(vec![])
        } else {
            self.head.forward(
                &mut self.graph,
                encoder,
                n,
                outputs,
                &mut self.layers[..routed],
                &mut self.profiler,
            )
        }
    }
}

#[test]
#[ignore = "requires the local Qwen4 GGUF and a Vulkan GPU"]
fn native_smoke() -> Result<()> {
    let mut engine = Engine::load(Path::new(DEFAULT_DIR), DEFAULT_SLOTS)?;

    engine.set_profiling(true);
    let messages = [("user", "What is 17 + 25? Answer with just the number.")];
    let cancelled = engine.generate_chat(&messages, 8, 0, true, |r, _| r.prefill_layer < 2)?;
    assert!(cancelled.cancelled);
    assert!(engine.sessions.active.prefix.is_empty());
    assert!(engine.set_prefill_batch(0).is_err());
    assert!(engine.set_prefill_batch(MAX_PREFILL + 1).is_err());
    let result = engine.generate(&messages, 8, 0, |_, _| true)?;
    assert_eq!(result.output, "42");
    assert_eq!(result.delta_prompt_tokens, result.processed);
    assert!(result.eos);
    assert_eq!(result.tokens, [19, 17]);
    let p = result.profile.unwrap();
    assert_eq!(p.prefill.route_readbacks, 40);
    assert_eq!(p.decode.route_readbacks, 80);
    assert_eq!(p.decode.result_readbacks, 2);
    assert_eq!(p.decode.readback_bytes, 2 * (40 * 256 * 4 + 4));
    assert_eq!(
        p.prefill.uploaded_bytes + p.decode.uploaded_bytes,
        result.uploaded_bytes
    );
    assert_eq!(result.hits + result.misses, (39 + 2) * 40 * 8);
    assert!(engine.set_gpu_layers(LAYERS + 1).is_err());
    if engine
        .graph
        .device
        .features()
        .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
        && engine.graph.device.limits().max_storage_buffer_binding_size
            >= (EXPERTS * EXPERT_BYTES) as u64
    {
        // Keep existing slots warm while switching between mixed and CPU routing.
        engine.set_gpu_layers(4)?;
        engine.set_cache_policy(CachePolicy::Adaptive);
        let hybrid = engine.generate(&messages, 8, 0, |_, _| true)?;
        assert_eq!(hybrid.tokens, result.tokens);
        assert_eq!(hybrid.cache_policy, CachePolicy::Adaptive);
        assert_eq!(hybrid.decode_hits + hybrid.decode_misses, 2 * 40 * 8);
        let p = hybrid.profile.unwrap();
        assert_eq!(p.prefill.route_readbacks, 36);
        assert_eq!(p.prefill.gpu_prompt_batches, 1);
        assert_eq!(p.prefill.gpu_prompt_rows, 39);
        assert_eq!(p.prefill.readback_bytes, 4 * (1 + 39 * (36 * 256 + 4 * 8)));
        assert_eq!(p.decode.uploaded_bytes, hybrid.decode_uploaded_bytes);
        assert_eq!(p.decode.route_readbacks, 2 * 36);
        assert_eq!(p.decode.readback_bytes, 2 * (36 * 256 * 4 + 4 + 4 * 8 * 4));
        assert_eq!(p.decode.result_readbacks, 2);
        assert_eq!(
            p.prefill.uploaded_bytes + p.decode.uploaded_bytes,
            hybrid.uploaded_bytes
        );
        // Abandon a partly recorded batch, then reuse the same device cache.
        let stopped = engine.generate_chat(&messages, 8, 0, true, |r, _| r.prefill_layer < 2)?;
        assert!(stopped.cancelled && engine.sessions.active.prefix.is_empty());
        assert!(
            engine.layers[..2]
                .iter()
                .all(|l| l.cache.resident().is_empty())
        );
        // The first two chunks carry only feedback. Three remaining rows
        // exercise the CPU tail and return the single head prediction.
        engine.set_prefill_batch(18)?;
        let split = engine.generate(&messages, 8, 0, |_, _| true)?;
        assert_eq!(split.tokens, result.tokens);
        assert_eq!((split.gpu_prompt_batches, split.gpu_prompt_rows), (2, 36));
        assert_eq!(split.delta_prompt_tokens, 36);
        assert_eq!(split.prefill_route_readbacks, 36 * 2 + 40);
        assert_eq!(
            split.prefill_readback_bytes,
            4 * (1 + 36 * (36 * 256 + 4 * 8) + 3 * 40 * 256)
        );
        assert_eq!(split.profile.unwrap().prefill.result_readbacks, 3);
        engine.set_prefill_routing(PrefillRouting::Cpu);
        let cpu = engine.generate(&messages, 8, 0, |_, _| true)?;
        assert_eq!(cpu.tokens, result.tokens);
        assert_eq!(cpu.gpu_prompt_batches, 0);
        assert_eq!(cpu.prefill_route_readbacks, 3 * 40);
        engine.set_gpu_layers(0)?;
        assert_eq!(
            engine.generate(&messages, 8, 0, |_, _| true)?.tokens,
            result.tokens
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the local Qwen4 GGUF and a Vulkan GPU"]
fn verify_profiled_layout() -> Result<()> {
    let mut engine = Engine::load_with_layout(
        Path::new(DEFAULT_DIR),
        DEFAULT_SLOTS,
        PrefillKernel::Standard,
        CacheLayout::Profiled,
    )?;
    let capacities = CacheLayout::Profiled.capacities(DEFAULT_SLOTS)?;
    for (l, n) in engine.layers.iter().zip(capacities) {
        assert_eq!(l.pool.size(), (n * EXPERT_BYTES) as u64);
        assert_eq!(l.cache.capacity(), n);
    }
    let prompt = [(
        "user",
        "List the first eight prime numbers in ascending order, separated by commas.",
    )];
    let greedy = engine.generate(&prompt, 40, 0, |_, _| true)?;
    assert_eq!(greedy.cache_layout, CacheLayout::Profiled);
    assert_eq!(greedy.output, "2, 3, 5, 7, 11, 13, 17, 19");
    let device = &engine.graph.device;
    if !device
        .features()
        .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
        || device.limits().max_storage_buffer_binding_size < (EXPERTS * EXPERT_BYTES) as u64
    {
        return Ok(());
    }
    // Include a 44-slot GPU pool, a 104-slot pool and CPU-routed layers.
    const GPU: usize = 20;
    engine.set_gpu_layers(GPU)?;
    engine.set_profiling(true);
    for policy in [CachePolicy::Lru, CachePolicy::Adaptive] {
        engine.set_cache_policy(policy);
        engine.reset(false);
        for l in &mut engine.layers {
            l.cache.begin_decode();
        }
        engine.profiler.begin();
        let expected = engine.tokenizer.chat(&prompt)?;
        let predictions = engine.batch(&expected, 0, BATCH, BATCH)?;
        assert_eq!(predictions.len(), BATCH);
        let stats = &engine.profiler.stats;
        assert_eq!(stats.route_readbacks, (LAYERS - GPU) as u64);
        assert_eq!(stats.result_readbacks, 1);
        assert_eq!(
            stats.gpu_fills,
            engine.layers[..GPU]
                .iter()
                .map(|l| l.cache.misses)
                .sum::<u64>()
        );
        let r = engine.generate(&prompt, 40, 0, |_, _| true)?;
        assert_eq!((&r.tokens, r.eos), (&greedy.tokens, greedy.eos));
        assert_eq!(r.prefill_route_readbacks, (LAYERS - GPU) as u64);
        assert!(
            engine
                .layer_stats()
                .iter()
                .all(|l| l.resident.len() <= l.capacity)
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the local Qwen4 GGUF and a Vulkan GPU"]
fn verify_mixed_routing_windows() -> Result<()> {
    const SLOTS: usize = TOP * 2;
    const ROUTED: usize = 3;
    let mut engine = Engine::load(Path::new(DEFAULT_DIR), SLOTS)?;
    let device = &engine.graph.device;
    if !device
        .features()
        .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
        || device.limits().max_storage_buffer_binding_size < (EXPERTS * EXPERT_BYTES) as u64
    {
        return Ok(());
    }
    engine.set_gpu_layers(ROUTED)?;
    engine.set_profiling(true);
    let input = engine
        .tokenizer
        .chat(&[("user", "Generate a short list of numbers.")])?;
    // Only two rows can always fit in sixteen slots. A larger window, a
    // prompt chunk and a replay without a head must all use CPU routing.
    for (n, outputs) in [(2, 2), (3, 3), (8, 8), (2, 1), (2, 0)] {
        let mut reference = None;
        for enabled in [false, true] {
            for l in &mut engine.layers {
                l.cache = cache::Cache::new(SLOTS);
            }
            engine.graph.gpu_verify_routing = enabled;
            engine.reset(false);
            engine.profiler.begin();
            let predictions = engine.batch(&input, 0, n, outputs)?;
            let stats = &engine.profiler.stats;
            let routed = if enabled && n == 2 && outputs == 2 {
                ROUTED
            } else {
                0
            };
            assert_eq!(stats.route_readbacks, (LAYERS - routed) as u64);
            assert_eq!(stats.gpu_verify_batches, u64::from(routed != 0));
            assert_eq!(
                stats.gpu_verify_rows,
                if routed == 0 { 0 } else { n as u64 }
            );
            assert_eq!(stats.result_readbacks, u64::from(outputs > 0));
            assert_eq!(
                stats.readback_bytes as usize,
                ((LAYERS - routed) * EXPERTS * n + outputs + routed * TOP * n) * 4
            );
            let caches: Vec<_> = engine.layers.iter().map(|l| l.cache.clone()).collect();
            let observed = (predictions, caches);
            if let Some(expected) = &reference {
                assert_eq!(&observed, expected);
            } else {
                reference = Some(observed);
            }
        }
    }
    // Prompt lookup must preserve cache feedback without replaying experts.
    let prompt = [(
        "user",
        "List the first eight prime numbers in ascending order, separated by commas.",
    )];
    let control = engine.generate(&prompt, 40, 0, |_, _| true)?;
    let lookup = engine.generate(&prompt, 40, 1, |_, _| true)?;
    assert_eq!(lookup.state_commits as u64, lookup.gpu_verify_batches);
    assert!(lookup.state_repairs > 0 && lookup.replays == 0);
    assert_eq!(lookup.gpu_verify_rows, 2 * lookup.gpu_verify_batches);
    assert_eq!(
        lookup.decode_route_readbacks,
        lookup.profile.unwrap().decode.route_readbacks
    );
    assert_eq!((lookup.tokens, lookup.eos), (control.tokens, control.eos));
    Ok(())
}

#[test]
#[ignore = "requires the local Qwen4 GGUF and a Vulkan GPU"]
fn verify_decode() -> Result<()> {
    let mut engine = Engine::load(Path::new(DEFAULT_DIR), DEFAULT_SLOTS)?;
    let mut greedy = vec![];
    for (prompt, expected, draft) in [
        ("What is the capital of Japan? One word.", "Tokyo", 0),
        (
            "List the first eight prime numbers in ascending order, separated by commas.",
            "2, 3, 5, 7, 11, 13, 17, 19",
            0,
        ),
        (
            "List the first eight prime numbers in ascending order, separated by commas.",
            "2, 3, 5, 7, 11, 13, 17, 19",
            3,
        ),
    ] {
        if draft > 0 {
            engine.set_cache_policy(CachePolicy::Adaptive);
        }
        let result = engine.generate_chat(&[("user", prompt)], 40, draft, true, |_, _| true)?;
        eprintln!("{}", serde_json::to_string(&result)?);

        assert_eq!(result.output, expected);
        assert!(result.eos);
        if draft > 0 {
            assert!(result.state_repairs > 0 && result.accepted > 0);
            assert_eq!(result.replays, 0);
            assert_eq!(
                result.decode_rows as usize,
                result.tokens.len() + result.proposed - result.accepted
            );
            assert_eq!(greedy, result.tokens);
            // Earlier rejected guesses must not appear in either the cached
            // recurrent state or the attention prefix of the following turn.
            let turns = [
                ("user", prompt),
                ("assistant", expected),
                ("user", "List the next three numbers in that sequence."),
            ];
            let cached = engine.generate_chat(&turns, 20, draft, true, |_, _| true)?;
            assert_eq!(cached.cached, result.prompt_tokens + result.tokens.len());
            let fresh = engine.generate(&turns, 20, 0, |_, _| true)?;
            assert_eq!((cached.tokens, cached.eos), (fresh.tokens, fresh.eos));
        } else {
            greedy = result.tokens;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the local Qwen4 GGUF and a Vulkan GPU"]
fn verify_prefix_reuse() -> Result<()> {
    let mut engine = Engine::load(Path::new(DEFAULT_DIR), DEFAULT_SLOTS)?;
    engine.set_cache_policy(CachePolicy::Adaptive);
    let turns = [
        ("user", "What is 19 + 23? Answer with the number."),
        ("assistant", "42"),
        (
            "user",
            "Now double that answer. Reply with just the new number.",
        ),
    ];
    let first = engine.generate_chat(&turns[..1], 8, 0, true, |_, _| true)?;
    assert_eq!(first.output, "42");
    let next = engine.generate_chat(&turns, 8, 0, true, |_, _| true)?;
    assert_eq!(next.cached, first.prompt_tokens + first.tokens.len());
    assert_eq!(next.processed + next.cached, next.prompt_tokens);
    let fresh = engine.generate_chat(&turns, 8, 0, true, |_, _| true)?;
    assert_eq!(fresh.cached, 0);
    assert_eq!(next.tokens, fresh.tokens);
    assert_eq!(fresh.output, "84");
    Ok(())
}

#[test]
#[ignore = "requires Qwen4 Q2_K, the optional DFlash 2 checkpoint and Vulkan"]
fn verify_neural_chat() -> Result<()> {
    let draft = Path::new(DRAFT_DIR);
    if !draft.join("model.safetensors").exists() {
        eprintln!("Skipping neural chat test (no DFlash 2 checkpoint)");
        return Ok(());
    }
    let mut engine = Engine::load(Path::new(DEFAULT_DIR), DEFAULT_SLOTS)?;
    engine.enable_dflash(draft)?;
    let turns = [
        (
            "user",
            "List the first eight prime numbers in ascending order, separated by commas.",
        ),
        ("assistant", "2, 3, 5, 7, 11, 13, 17, 19"),
        ("user", "Now list the next eight in the same format."),
    ];
    let greedy = engine.generate_chat(&turns[..1], 40, 0, true, |_, _| true)?;
    assert!(greedy.eos && !greedy.neural_draft);
    assert_eq!(greedy.output, turns[1].1);
    // Greedy generation had no draft KV. Switching modes must rebuild it.
    let switched = engine.generate_chat(&turns, 5, 7, true, |_, _| true)?;
    assert_eq!(switched.cached, 0);
    assert_eq!(switched.tokens.len(), 5);
    assert!(switched.neural_draft && switched.proposed > 0);
    let first = engine.generate_chat(&turns[..1], 40, 7, true, |_, _| true)?;
    assert_eq!(first.tokens, greedy.tokens);
    assert!(first.eos && first.accepted > 0);
    assert_eq!(first.draft_vocab_rows, device::VOCAB);
    assert_eq!(first.skipped_proposals, 0);
    engine.set_verify_window(VerifyWindow::Adaptive)?;
    engine.set_draft_vocab(DraftVocab::Reduced)?;
    let next = engine.generate_chat(&turns, 40, 3, true, |_, _| true)?;
    assert_eq!(next.draft_vocab, DraftVocab::Reduced);
    assert_eq!(next.verify_window, VerifyWindow::Adaptive);
    assert!(
        next.draft_calls > 0 && (24_000..=draft_vocab::CAPACITY).contains(&next.draft_vocab_rows)
    );
    assert_eq!(next.cached, first.prompt_tokens + first.tokens.len());
    assert_eq!(next.processed + next.cached, next.prompt_tokens);
    assert_eq!(next.replays, 0);
    assert!(next.neural_draft && next.proposed > 0);
    let fresh = engine.generate(&turns, 40, 0, |_, _| true)?;
    assert_eq!((fresh.trimmed_blocks, fresh.skipped_proposals), (0, 0));
    assert_eq!(next.tokens, fresh.tokens);
    assert_eq!(next.eos, fresh.eos);
    assert!(fresh.tokens.starts_with(&switched.tokens));
    let cancelled = engine.generate_chat(&turns[..1], 40, 7, true, |r, _| r.proposed == 0)?;
    assert!(cancelled.cancelled && engine.sessions.active.prefix.is_empty());
    // Auto calibrates only on real single-token advances. Verify that
    // cached continuations and cancellation do not inherit a prior policy.
    let brief = engine.generate(&turns[..1], 5, DraftMode::Auto, |_, _| true)?;
    assert_eq!(brief.tokens, greedy.tokens[..5]);
    assert_eq!(brief.auto_draft.unwrap().greedy_steps, 4);
    assert_eq!(brief.proposed, 0);
    assert_eq!((brief.draft_calls, brief.draft_vocab_rows), (0, 0));
    engine.set_draft_vocab(DraftVocab::Guarded)?;
    let auto = engine.generate_chat(&turns[..1], 40, DraftMode::Auto, true, |_, _| true)?;
    assert!(auto.eos && auto.auto_draft.unwrap().draft_batches > 0);
    assert!(auto.draft_reduced_calls > 0 && auto.draft_reduced_calls < auto.draft_calls);
    assert_eq!(auto.tokens, greedy.tokens);
    let follow = engine.generate_chat(&turns, 40, DraftMode::Auto, true, |_, _| true)?;
    assert_eq!(follow.cached, auto.prompt_tokens + auto.tokens.len());
    assert_eq!((follow.tokens, follow.eos), (fresh.tokens, fresh.eos));
    let stopped = engine.generate_chat(&turns[..1], 40, DraftMode::Auto, true, |r, _| {
        r.auto_draft.unwrap().draft_batches == 0
    })?;
    assert!(stopped.cancelled && engine.sessions.active.prefix.is_empty());
    assert_eq!((stopped.draft_calls, stopped.draft_reduced_calls), (1, 0));
    let stats = stopped.auto_draft.unwrap();
    assert_eq!((stats.greedy_steps, stats.draft_batches), (3, 1));
    // A cancelled or shortened block must not persist its guesses in the
    // next conversation. Exercise rollback and the no-GPU-routing path.
    let prose = [(
        "user",
        "Write a short story about a violin maker who discovers a map under the floorboards. Use about 130 words and include a single line of dialogue.",
    )];
    let pruned = engine.generate(&prose, 48, 7, |_, _| true)?;
    assert!(pruned.skipped_proposals > 0 && pruned.trimmed_blocks > 0);
    assert_eq!(
        pruned.decode_rows as usize,
        pruned.tokens.len() + usize::from(pruned.eos) - 1 + pruned.proposed - pruned.accepted
    );
    let control = engine.generate(&prose, 48, 0, |_, _| true)?;
    assert_eq!((pruned.tokens, pruned.eos), (control.tokens, control.eos));
    Ok(())
}
