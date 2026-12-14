use super::{CliResult, Job, Run, Shared, State, Status, Timings, now_ms};
use portable_moe::{
    gpu::Gpu,
    qwen::{
        CacheLayout, CachePlan, CachePolicy, Concurrency, ContextPlan, ContextSize, DraftHead,
        DraftMode, DraftVocab, Engine, ExpertKernel, KvCache, LayerStats, LoadOptions,
        LoadedEngine, PrefillKernel, PrefillRouting, Report, SlotCount, TargetRows, VerifyWindow,
    },
};
use serde::Serialize;
use serde_json::json;
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};

type Model = Arc<Mutex<Engine>>;
mod scheduler;
pub(super) use scheduler::dispatch;

#[derive(Serialize)]
pub(super) struct CheckpointChoice {
    pub name: &'static str,
    pub architecture: &'static str,
    pub supports_kv_migration: bool,
    pub bytes: u64,
    #[serde(skip)]
    pub path: PathBuf,
}

#[derive(Default, Serialize)]
pub(super) struct Native {
    pub checkpoints: Vec<CheckpointChoice>,
    pub checkpoint: Option<&'static str>,
    #[serde(skip)]
    pub dir: PathBuf,
    pub max_running: usize,
    /// User-selected policy. The resolved limit is on the loaded pool.
    pub target_rows: TargetRows,
    pub supports_auto_rows: bool,
    pub max_target_rows: usize,
    pub automatic_running: bool,
    #[serde(skip)]
    pub requested_running: Concurrency,
    pub pool: Option<portable_moe::qwen::PoolStats>,
    pub kv_cache: KvCache,
    pub kv_host_mib: u32,
    pub kv_migration: bool,
    pub elastic_experts: bool,
    pub share_prefixes: bool,
    /// Target pages including the sparse index, excluding per-chat DFlash rings.
    pub kv_bytes_per_token: std::collections::BTreeMap<KvCache, usize>,
    pub kv_bytes_per_session: usize,
    #[serde(skip)]
    pub requested_context: ContextSize,
    pub context_length: Option<usize>,
    pub context_plan: Option<ContextPlan>,
    pub session_capacity: usize,
    pub extra_session_bytes: u64,
    pub slots: usize,
    pub requested_slots: SlotCount,
    pub reserve_mib: Option<u32>,
    pub cache_plan: Option<CachePlan>,
    pub expert_host_mib: Option<u32>,
    pub cache_runtime: Option<portable_moe::qwen::CacheRuntime>,
    pub gpu_route_layers: usize,
    pub cache_policy: CachePolicy,
    pub cache_layout: CacheLayout,
    pub supports_tiered: bool,
    pub prefill_kernel: PrefillKernel,
    pub expert_kernel: ExpertKernel,
    pub short_windows: bool,
    pub overlap_transfers: bool,
    pub prefill_routing: PrefillRouting,
    pub dflash: bool,
    pub batch_drafts: bool,
    pub draft_head: DraftHead,
    pub active_draft_head: Option<DraftHead>,
    pub draft_vocab: DraftVocab,
    pub verify_window: VerifyWindow,
    pub supports_auto_draft: bool,
    pub supports_cpu_experts: bool,
    pub prefill_batch: usize,
    pub layers: Vec<LayerStats>,
    #[serde(skip)]
    pub model: Option<Model>,
    #[serde(skip)]
    pub(super) decode_steps: u64,
}

impl Native {
    /// CLI paths pin one checkpoint. Otherwise enumerate only the known
    /// local directories. HTTP clients select by name, never by file path.
    pub(super) fn discover(dir: Option<PathBuf>, dflash: bool) -> Self {
        let paths = match &dir {
            Some(path) => vec![path.clone()],
            None => portable_moe::models::Model::ALL
                .into_iter()
                .filter(|m| m.is_moe() && (!dflash || m.supports_dflash()))
                .map(|m| PathBuf::from(m.default_dir()))
                .collect(),
        };
        let mut checkpoints = Vec::<CheckpointChoice>::new();
        for path in paths {
            let Ok((model, bytes)) = portable_moe::qwen::inspect_checkpoint(&path) else {
                continue;
            };
            if !model.is_moe()
                || (dflash && !model.supports_dflash())
                || checkpoints.iter().any(|c| c.name == model.name())
            {
                continue;
            }
            checkpoints.push(CheckpointChoice {
                name: model.name(),
                architecture: model.architecture(),
                supports_kv_migration: model.supports_kv_migration(),
                bytes,
                path,
            });
        }
        let selected = checkpoints.first();
        let checkpoint = selected.map(|c| c.name);
        let dir = selected
            .map(|c| c.path.clone())
            .or(dir)
            .unwrap_or_else(|| portable_moe::qwen::DEFAULT_DIR.into());
        Self {
            dir,
            checkpoint,
            checkpoints,
            ..Self::default()
        }
    }

    pub(super) fn set_running(&mut self, mode: Concurrency) {
        self.requested_running = mode;
        self.automatic_running = mode == Concurrency::Auto;
        self.max_running = match mode {
            Concurrency::Auto => 0,
            Concurrency::Single => 1,
            Concurrency::Fixed(n) => n,
        };
        self.session_capacity = self.max_running.max(2);
    }
}

fn log(s: &mut State, line: String) {
    s.engine
        .logs
        .push_back(format!("{} I wgpu · {line}", now_ms()));
    while s.engine.logs.len() > 300 {
        s.engine.logs.pop_front();
    }
}

fn ready(s: &mut State, loaded: LoadedEngine) {
    let LoadedEngine {
        engine, cache_plan, ..
    } = loaded;
    let native = s.native.as_mut().unwrap();
    native.slots = cache_plan.slots_per_layer;
    native.cache_plan = Some(cache_plan);
    native.cache_runtime = Some(engine.cache_runtime());
    native.prefill_batch = engine.prefill_batch();
    native.active_draft_head = engine.draft_head();
    native.extra_session_bytes = engine.extra_session_bytes();
    native.kv_bytes_per_session = engine.kv_bytes_per_session();
    let plan = engine.context_plan();
    native.context_plan = Some(plan);
    native.max_running = plan.running_slots;
    native.pool = engine.pool_stats();
    native.session_capacity = if native.pool.is_some() {
        plan.running_slots
    } else {
        2
    };
    native.context_length = Some(plan.tokens);
    native.layers = engine.layer_stats();
    let model = engine.model();
    let size = engine.checkpoint_bytes();
    native.checkpoint = Some(model.name());
    native.model = Some(Arc::new(Mutex::new(engine)));
    native.decode_steps = 0;
    s.engine.running = true;
    s.engine.started = Some(now_ms());
    s.engine.error = None;
    s.engine.reset_native();
    s.upstream = Status {
        model: Some(format!("{} · Native", model.name())),
        meta: json!({"architecture":model.architecture(),"n_ctx":plan.tokens,"ftype":"Q2_K","size":size}),
        slots: (0..native.max_running)
            .map(|id| json!({"id":id,"ctx":plan.tokens,"busy":false,"task":-1,"tokens":0}))
            .collect(),
        slot_count: Some(native.max_running),
        busy_slots: Some(0),
        queued: Some(0),
        cached: Some(0),
        prompt_total: Some(0),
        generated_total: Some(0),
        prompt_seconds: Some(0.),
        decode_seconds: Some(0.),
        drafts: Some(0),
        accepted: Some(0),
        ..Default::default()
    };
    log(
        s,
        format!(
            "{} Q2_K ready on {} · native Vulkan · {} expert slots, {} MiB · {} sizing retries",
            model.name(),
            Gpu::open().name(),
            cache_plan.total_slots,
            cache_plan.pool_bytes >> 20,
            cache_plan.retries
        ),
    );
}

/// Load outside the state lock. Both the HTTP handler and cancellation must
/// remain responsive during checkpoint transfers.
pub(super) fn manage(state: Shared) {
    thread::spawn(move || {
        loop {
            thread::sleep(Duration::from_millis(150));
            let mut s = state.lock().unwrap();
            if s.dispatching || !s.running.is_empty() || s.engine.wanted == s.engine.running {
                continue;
            }
            if !s.engine.wanted {
                let native = s.native.as_mut().unwrap();
                native.layers.clear();
                native.cache_plan = None;
                native.cache_runtime = None;
                native.pool = None;
                native.active_draft_head = None;
                native.set_running(native.requested_running);
                native.extra_session_bytes = 0;
                native.kv_bytes_per_session = 0;
                native.context_plan = None;
                native.context_length = native.requested_context.fixed();
                native.slots = native.requested_slots.minimum();
                let model = native.model.take();
                s.engine.running = false;
                s.engine.started = None;
                s.upstream = Status::default();
                log(&mut s, "Model unloaded".into());
                drop(s);
                drop(model);
                continue;
            }
            s.engine.error = None;
            let config = s.native.as_ref().expect("native console");
            let checkpoint = config.dir.clone();
            let expert_kernel = config.expert_kernel;
            let concurrency = config.requested_running;
            let target_rows = config.target_rows;
            let batch_drafts = config.batch_drafts;
            let draft_head = config.draft_head;
            let kv_cache = config.kv_cache;
            let kv_host_mib = config.kv_host_mib;
            let kv_migration = config.kv_migration;
            let elastic_experts = config.elastic_experts;
            let share_prefixes = config.share_prefixes;
            let context = config.requested_context;
            let short_windows = config.short_windows;
            let overlap_transfers = config.overlap_transfers;
            let reserve_mib = config.reserve_mib;
            let expert_host_mib = config.expert_host_mib;
            let (slots, gpu_layers, kernel, routing, dflash, layout) = (
                config.requested_slots,
                config.gpu_route_layers,
                config.prefill_kernel,
                config.prefill_routing,
                config.dflash,
                config.cache_layout,
            );
            log(
                &mut s,
                format!(
                    "Loading 40 layers · {layout:?} cache · slots {slots:?} · {gpu_layers} GPU routing layers"
                ),
            );
            drop(s);
            let loaded = std::panic::catch_unwind(|| -> anyhow::Result<LoadedEngine> {
                let options = LoadOptions {
                    context,
                    kv_cache,
                    kv_host_mib,
                    slots,
                    reserve_mib,
                    expert_host_mib,
                    prefill_kernel: kernel,
                    cache_layout: layout,
                    expert_kernel,
                    short_windows,
                    gpu_layers,
                    dflash,
                    draft_head,
                };
                let dir = checkpoint.as_path();
                let mut loaded = if concurrency == Concurrency::Single {
                    Engine::load_for_chat(dir, options)?
                } else {
                    Engine::load_batched(dir, options, concurrency)?
                };
                routing.validate(
                    loaded.cache_plan.gpu_route_layers,
                    loaded.cache_plan.slots_per_layer,
                )?;
                loaded.engine.set_prefill_routing(routing);
                loaded.engine.set_transfer_overlap(overlap_transfers)?;
                if let Some(pool) = loaded.engine.pool_stats() {
                    loaded.engine.set_elastic_experts(elastic_experts)?;
                    loaded.engine.set_prefix_sharing(share_prefixes)?;
                    if !kv_migration {
                        loaded.engine.set_kv_migration(false)?;
                    }
                    loaded.engine.set_draft_batching(batch_drafts)?;
                    match target_rows {
                        TargetRows::Fixed(n) => {
                            loaded.engine.set_target_rows(n.min(pool.target_capacity))?
                        }
                        TargetRows::Auto => loaded.engine.set_target_policy(TargetRows::Auto)?,
                    }
                }
                Ok(loaded)
            })
            .map_err(|_| anyhow::anyhow!("GPU initialization failed"))
            .and_then(|v| v);
            let mut s = state.lock().unwrap();
            if !s.engine.wanted
                || s.native.as_ref().unwrap().requested_context != context
                || s.native.as_ref().unwrap().requested_running != concurrency
                || s.native.as_ref().unwrap().kv_cache != kv_cache
                || s.native.as_ref().unwrap().kv_host_mib != kv_host_mib
                || s.native.as_ref().unwrap().kv_migration != kv_migration
                || s.native.as_ref().unwrap().elastic_experts != elastic_experts
                || s.native.as_ref().unwrap().share_prefixes != share_prefixes
                || s.native.as_ref().unwrap().expert_host_mib != expert_host_mib
                || s.native.as_ref().unwrap().reserve_mib != reserve_mib
                || s.native.as_ref().unwrap().requested_slots != slots
                || s.native.as_ref().unwrap().cache_layout != layout
                || s.native.as_ref().unwrap().overlap_transfers != overlap_transfers
                || s.native.as_ref().unwrap().target_rows != target_rows
                || s.native.as_ref().unwrap().batch_drafts != batch_drafts
                || s.native.as_ref().unwrap().draft_head != draft_head
            {
                continue;
            }
            match loaded {
                Ok(engine) => ready(&mut s, engine),
                Err(err) => {
                    s.engine.error = Some(format!("{err:#}"));
                    s.engine.wanted = false;
                    log(&mut s, format!("Load failed · {err:#}"));
                }
            }
        }
    });
}

fn update(s: &mut State, r: &Report, engine: &Engine, draft: DraftMode) -> bool {
    let run = s.running.first_mut().unwrap();
    render(&mut s.upstream, run, r, draft);
    s.native.as_mut().unwrap().layers = engine.layer_stats();
    s.native.as_mut().unwrap().cache_runtime = Some(engine.cache_runtime());
    s.upstream.busy_slots = Some(1);
    !run.cancelled
}

fn render(status: &mut Status, run: &mut Run, r: &Report, draft: DraftMode) {
    run.output.clone_from(&r.output);
    run.timings = Some(Timings {
        prompt_n: Some(r.processed as u64),
        predicted_n: Some(r.tokens.len() as u64),
        prompt_per_second: Some(r.prefill_per_second),
        predicted_per_second: (r.decode_ms > 0.).then_some(r.decode_per_second),
        prompt_ms: Some(r.prefill_ms),
        predicted_ms: Some(r.decode_ms),
        cache_n: Some(r.cached as u64),
    });
    run.native = Some(r.clone());
    let slot = run.slot.unwrap_or(0);
    status.slots[slot] = json!({"id":slot,"busy":true,"task":run.id,"ctx":r.context_length,"processed":r.processed,
        "tokens":r.processed+r.cached+r.tokens.len(),"cached":r.cached,"decoded":r.tokens.len(),
        "speculative":r.auto_draft.and_then(|a| a.last_drafted).unwrap_or(matches!(draft, DraftMode::Fixed(1..)))});
}

pub(super) fn generate(state: &Shared, model: Model, job: &Job) -> CliResult<()> {
    let messages: Vec<_> = job
        .messages
        .iter()
        .map(|m| (m.role.as_str(), m.content.as_str()))
        .collect();
    let limit = job.max_tokens.unwrap_or(96).clamp(1, 4096) as usize;
    let draft = job.draft.unwrap_or(DraftMode::Fixed(0));
    let mut engine = model
        .lock()
        .map_err(|_| "Reload the native engine after a GPU error")?;
    engine.set_cache_policy(job.cache_policy.unwrap_or_default());
    engine.set_expert_kernel(job.expert_kernel.unwrap_or_default())?;
    engine.set_draft_vocab(job.draft_vocab.unwrap_or_default())?;
    engine.set_verify_window(job.verify_window.unwrap_or_default())?;
    engine.set_cpu_expert_layers(job.cpu_expert_layers)?;
    engine.set_profiling(job.profile);
    engine.generate_chat_in(
        job.session_id.as_deref(),
        &messages,
        limit,
        draft,
        job.cache_prompt.unwrap_or(false),
        |r, e| update(&mut state.lock().unwrap(), r, e, draft),
    )?;
    Ok(())
}

pub(super) fn finish(s: &mut State, run: &Run) {
    let u = &mut s.upstream;
    u.slots[run.slot.unwrap_or(0)]["busy"] = json!(false);
    u.busy_slots = Some(u.slots.iter().filter(|v| v["busy"] == true).count());
    if run.cancelled || run.error.is_some() {
        log(
            s,
            format!(
                "Task #{} · {}",
                run.id,
                run.error.as_deref().unwrap_or("stopped")
            ),
        );
        return;
    }
    if let Some(r) = &run.native {
        let steps = &mut s.native.as_mut().unwrap().decode_steps;
        *steps += (r.tokens.len() + usize::from(r.eos)).saturating_sub(1) as u64;
        *u.prompt_total.get_or_insert(0) += r.processed as u64;
        *u.cached.get_or_insert(0) += r.cached as u64;
        *u.generated_total.get_or_insert(0) += r.tokens.len() as u64;
        *u.drafts.get_or_insert(0) += r.proposed as u64;
        *u.accepted.get_or_insert(0) += r.accepted as u64;
        *u.prompt_seconds.get_or_insert(0.) += r.prefill_ms / 1000.;
        *u.decode_seconds.get_or_insert(0.) += r.decode_ms / 1000.;
        u.prefill_rate = Some(u.prompt_total.unwrap() as f64 / u.prompt_seconds.unwrap());
        u.decode_rate = u
            .decode_seconds
            .filter(|v| *v > 0.)
            .map(|v| *steps as f64 / v);
        s.engine.record_native(run);
        log(
            s,
            format!(
                "Task #{} · {} prompt · {} output · {} hits · {} uploads · {} CPU expert calls · {}/{} drafts accepted",
                run.id,
                r.processed,
                r.tokens.len(),
                r.hits,
                r.misses - r.cpu_experts,
                r.cpu_experts,
                r.accepted,
                r.proposed
            ),
        );
    }
}
