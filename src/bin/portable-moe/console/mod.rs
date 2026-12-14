mod native;
mod runtime;
use portable_moe::qwen::{
    CacheLayout, CachePolicy, Concurrency, ContextSize, DraftHead, DraftMode, DraftVocab,
    ExpertKernel, KvCache, PrefillKernel, PrefillRouting, Report, SlotCount, TargetRows,
    VerifyWindow,
};
mod upstream;

use super::{CliResult, qwen};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    sync::{Arc, Mutex},
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tiny_http::{Header, Method, Request, Response, Server};
use upstream::{Llama, Status, Timings};

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Model,
    Expert,
}

#[derive(Clone, Deserialize)]
struct Job {
    mode: Mode,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    messages: Vec<Message>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    session_id: Option<String>,
    cache_prompt: Option<bool>,
    cache_policy: Option<CachePolicy>,
    expert_kernel: Option<ExpertKernel>,
    #[serde(default)]
    cpu_expert_layers: usize,
    draft: Option<DraftMode>,
    draft_vocab: Option<DraftVocab>,
    verify_window: Option<VerifyWindow>,
    #[serde(default)]
    profile: bool,
}

#[derive(Clone, Deserialize, Serialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Clone, Serialize)]
struct Run {
    id: u64,
    slot: Option<usize>,
    mode: Mode,
    model: String,
    started: u64,
    elapsed_ms: Option<u64>,
    prompt: String,
    output: String,
    timings: Option<Timings>,
    native: Option<Report>,
    samples: Vec<Value>,
    error: Option<String>,
    cancelled: bool,
    input: Value,
}

#[derive(Serialize)]
struct Pending {
    #[serde(flatten)]
    run: Run,
    #[serde(skip)]
    job: Job,
}

#[derive(Default, Serialize)]
struct State {
    engine: runtime::Engine,
    native: Option<native::Native>,
    hardware: Value,
    series: VecDeque<Value>,
    upstream: Status,
    expert_available: bool,
    #[serde(flatten, serialize_with = "serialize_running")]
    running: Vec<Run>,
    waiting: VecDeque<Pending>,
    #[serde(skip)]
    dispatching: bool,
    history: VecDeque<Run>,
    #[serde(skip)]
    next_id: u64,
}
// Preserve the original two response fields for existing console clients.
fn serialize_running<S: serde::Serializer>(runs: &[Run], serializer: S) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeMap;
    let mut map = serializer.serialize_map(Some(3))?;
    map.serialize_entry("active", &runs.first())?;
    map.serialize_entry("secondary", &runs.get(1))?;
    map.serialize_entry("additional", runs.get(2..).unwrap_or_default())?;
    map.end()
}
type Shared = Arc<Mutex<State>>;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(super) fn serve(args: Vec<String>) -> CliResult<()> {
    let mut port = 8742u16;
    let mut llama_port = 8743u16;
    let mut slice = PathBuf::from(qwen::DEFAULT_SLICE);
    let mut managed = false;
    let mut local = false;
    let mut dir = None;
    let mut start_unloaded = false;
    let mut max_running = None;
    let mut target_rows = None;
    let mut dflash = false;
    let mut batch_drafts = true;
    let mut draft_vocab = None;
    let mut draft_head = None;
    let mut verify_window = None;
    let mut requested_slots = None;
    let mut reserve_mib = None;
    let mut expert_host_mib = None;
    let mut gpu_layers = 0;
    let mut cache_policy = None;
    let mut layout = None;
    let mut prefill_kernel = None;
    let mut kv_cache = None;
    let mut kv_host_mib = None;
    let mut kv_migration = true;
    let mut elastic_experts = false;
    let mut share_prefixes = false;
    let mut context = None;
    let mut expert_kernel = None;
    let mut short_windows = false;
    let mut overlap_transfers = false;
    let mut prefill_routing = None;
    let mut args = args.into_iter();
    while let Some(flag) = args.next() {
        if flag == "--start-unloaded" {
            start_unloaded = true;
            continue;
        }
        if flag == "--overlap-transfers" {
            overlap_transfers = true;
            continue;
        }
        if flag == "--short-windows" {
            short_windows = true;
            continue;
        }
        if flag == "--dflash" {
            dflash = true;
            continue;
        }
        if flag == "--share-prefixes" {
            share_prefixes = true;
            continue;
        }
        if flag == "--elastic-experts" {
            elastic_experts = true;
            continue;
        }
        if flag == "--no-kv-migration" {
            kv_migration = false;
            continue;
        }
        if flag == "--serial-drafts" {
            batch_drafts = false;
            continue;
        }
        if flag == "--native" {
            local = true;
            continue;
        }
        if flag == "--managed" {
            managed = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--dir" => dir = Some(PathBuf::from(value)),
            "--target-rows" => {
                target_rows = Some(value.parse::<TargetRows>()?);
            }
            "--max-running" => {
                max_running = Some(
                    value
                        .parse::<Concurrency>()
                        .map_err(|_| "use --max-running auto|1..8 with --native")?,
                )
            }
            "--gpu-route-layers" => gpu_layers = value.parse()?,
            "--cache-policy" => cache_policy = Some(value.parse::<CachePolicy>()?),
            "--cache-layout" => layout = Some(value.parse::<CacheLayout>()?),
            "--kv-cache" => kv_cache = Some(value.parse::<KvCache>()?),
            "--kv-host-mib" => kv_host_mib = Some(value.parse::<u32>()?),
            "--context" => context = Some(value.parse::<ContextSize>()?),
            "--prefill-kernel" => prefill_kernel = Some(value.parse::<PrefillKernel>()?),
            "--expert-kernel" => expert_kernel = Some(value.parse::<ExpertKernel>()?),
            "--draft-vocab" => draft_vocab = Some(value.parse::<DraftVocab>()?),
            "--draft-head" => draft_head = Some(value.parse::<DraftHead>()?),
            "--verify-window" => verify_window = Some(value.parse::<VerifyWindow>()?),
            "--prefill-routing" => prefill_routing = Some(value.parse::<PrefillRouting>()?),
            "--slots" => requested_slots = Some(value.parse::<SlotCount>()?),
            "--expert-host-mib" => expert_host_mib = Some(value.parse()?),
            "--vram-reserve-mib" => reserve_mib = Some(value.parse()?),
            "--port" => port = value.parse()?,
            "--llama-port" => llama_port = value.parse()?,
            "--expert" => slice = value.into(),
            _ => return Err(format!("unknown console option {flag}").into()),
        }
    }
    if max_running.is_some() && !local {
        return Err("use --max-running auto|1..8 with --native".into());
    }
    if target_rows.is_some() && (!local || max_running.unwrap_or_default() == Concurrency::Single) {
        return Err("use --target-rows auto|8..32 with --native --max-running auto|2..8".into());
    }
    if gpu_layers > portable_moe::qwen::LAYERS || (gpu_layers > 0 && !local) {
        return Err("use --gpu-route-layers 0..40 with --native".into());
    }
    if cache_policy.is_some() && !local {
        return Err("use --cache-policy with --native".into());
    }
    if layout.is_some() && !local {
        return Err("use --cache-layout with --native".into());
    }
    let layout = layout.unwrap_or_default();
    let slots = requested_slots.unwrap_or_default();
    if local {
        slots.validate(layout, reserve_mib)?;
    } else if requested_slots.is_some_and(SlotCount::automatic)
        || reserve_mib.is_some()
        || expert_host_mib.is_some()
    {
        return Err("use automatic expert sizing with --native".into());
    }
    dflash |= draft_vocab.is_some() || verify_window.is_some() || draft_head.is_some();
    if !batch_drafts
        && (!local || !dflash || max_running.unwrap_or_default() == Concurrency::Single)
    {
        return Err("use --serial-drafts with continuous native DFlash".into());
    }
    if dflash && !local {
        return Err("use --dflash, --draft-vocab or --verify-window with --native".into());
    }
    if share_prefixes && (!local || max_running.unwrap_or_default() == Concurrency::Single) {
        return Err("use --share-prefixes with --native --max-running auto|2..8".into());
    }
    if elastic_experts && (!local || max_running.unwrap_or_default() == Concurrency::Single) {
        return Err("use --elastic-experts with --native --max-running auto|2..8".into());
    }
    if !kv_migration && !local {
        return Err("use --no-kv-migration with --native".into());
    }
    if kv_host_mib.is_some() && !local {
        return Err("use --kv-host-mib with --native".into());
    }
    if kv_cache.is_some() && !local {
        return Err("use --kv-cache with --native".into());
    }
    if context.is_some() && !local {
        return Err("use --context with --native".into());
    }
    let context = context.unwrap_or_default();
    if prefill_kernel.is_some() && !local {
        return Err("use --prefill-kernel with --native".into());
    }
    if short_windows && !local {
        return Err("use --short-windows with --native".into());
    }
    if start_unloaded && !local {
        return Err("use --start-unloaded with --native".into());
    }
    if expert_kernel.is_some() && !local {
        return Err("use --expert-kernel with --native".into());
    }
    if prefill_routing.is_some() && !local {
        return Err("use --prefill-routing with --native".into());
    }
    let prefill_routing = prefill_routing.unwrap_or_default();
    prefill_routing.validate(gpu_layers, slots.minimum())?;
    if overlap_transfers
        && (!local
            || expert_kernel != Some(ExpertKernel::Matrix)
            || gpu_layers == 0
            || prefill_routing == PrefillRouting::Cpu)
    {
        return Err(
            "--overlap-transfers requires native matrix experts and GPU prompt routing".into(),
        );
    }
    if dir.is_some() && !local {
        return Err("use --dir with --native".into());
    }
    if local && managed {
        return Err("choose either --native or --managed".into());
    }
    if port == 0 || llama_port == 0 || port == llama_port {
        return Err("use two distinct nonzero ports".into());
    }
    let server = Server::http(("127.0.0.1", port)).map_err(|e| e.to_string())?;
    if !std::path::Path::new("web/dist/index.html").is_file() {
        return Err(
            "Build the console first with pnpm --dir web install and pnpm --dir web build".into(),
        );
    }
    if managed && std::net::TcpStream::connect(("127.0.0.1", llama_port)).is_ok() {
        return Err(format!("Port {llama_port} is in use. Run console without --managed to monitor the existing server.").into());
    }
    let llama = Llama::new(llama_port);
    let state = Shared::default();
    {
        let mut s = state.lock().unwrap();
        s.engine.managed = managed || local;
        s.engine.wanted = s.engine.managed && !start_unloaded;
        if local {
            s.native = Some(native::Native {
                slots: slots.minimum(),
                target_rows: target_rows.unwrap_or_default(),
                supports_auto_rows: true,
                max_target_rows: portable_moe::qwen::MAX_TARGET_ROWS,
                requested_slots: slots,
                reserve_mib,
                expert_host_mib,
                gpu_route_layers: gpu_layers,
                cache_policy: cache_policy.unwrap_or_default(),
                cache_layout: layout,
                supports_tiered: true,
                kv_cache: kv_cache.unwrap_or_default(),
                kv_host_mib: kv_host_mib.unwrap_or_default(),
                kv_migration,
                elastic_experts,
                share_prefixes,
                kv_bytes_per_token: [KvCache::F32, KvCache::F16, KvCache::Int8, KvCache::Int4]
                    .into_iter()
                    .map(|format| (format, format.attention_bytes_per_token()))
                    .collect(),
                prefill_kernel: prefill_kernel.unwrap_or_default(),
                expert_kernel: expert_kernel.unwrap_or_default(),
                short_windows,
                overlap_transfers,
                prefill_routing,
                dflash,
                batch_drafts,
                draft_head: draft_head.unwrap_or_default(),
                supports_auto_draft: dflash,
                draft_vocab: draft_vocab.unwrap_or_default(),
                verify_window: verify_window.unwrap_or_default(),
                supports_cpu_experts: true,

                requested_context: context,
                context_length: context.fixed(),
                ..native::Native::discover(dir, dflash)
            });
            s.native
                .as_mut()
                .unwrap()
                .set_running(max_running.unwrap_or_default());
        }
        s.engine.port = llama_port;
    }
    if local {
        native::manage(state.clone());
    }
    if managed {
        runtime::manage(state.clone(), llama_port);
    }
    runtime::hardware(state.clone());
    let poll_state = state.clone();
    let poll_llama = llama.clone();
    let poll_slice = slice.clone();
    thread::spawn(move || {
        loop {
            let polling = !local && (!managed || poll_state.lock().unwrap().engine.running);
            let status = if polling {
                poll_llama.status()
            } else {
                Status::default()
            };
            {
                let mut s = poll_state.lock().unwrap();
                if status.model.is_some() {
                    s.engine.started.get_or_insert_with(now_ms);
                }
                let active = s.running.first().and_then(|r| r.timings.as_ref());
                let rates = s
                    .running
                    .iter()
                    .filter_map(|r| r.timings.as_ref()?.predicted_per_second);
                let point = json!({"time":now_ms(), "decode":rates.reduce(|a,b|a+b).or(status.live_decode),
                    "prefill":active.and_then(|r|r.prompt_per_second).or(status.live_prefill),
                    "gpu":s.hardware["gpu_load"],"cpu":s.hardware["cpu_load"],"watts":s.hardware["power"],
                    "vram":s.hardware["vram"],"temp":s.hardware["temperature"],"disk":s.hardware["disk_read"]});
                s.series.push_back(point);
                while s.series.len() > 60 {
                    s.series.pop_front();
                }
                if !local {
                    s.upstream = status;
                }
                s.expert_available = poll_slice.is_file();
            }
            thread::sleep(Duration::from_secs(1));
        }
    });
    println!("Inference console on http://127.0.0.1:{port}/");
    for request in server.incoming_requests() {
        // A disconnected tab should never take down the monitoring process.
        if let Err(err) = handle(request, port, &state, &llama, &slice) {
            eprintln!("console: {err}");
        }
    }
    Ok(())
}

fn handle(
    mut request: Request,
    port: u16,
    state: &Shared,
    llama: &Llama,
    slice: &std::path::Path,
) -> CliResult<()> {
    let hosts = [format!("127.0.0.1:{port}"), format!("localhost:{port}")];
    let header = |key| {
        request
            .headers()
            .iter()
            .find(|h| h.field.equiv(key))
            .map(|h| h.value.as_str())
    };
    if !hosts.iter().any(|h| Some(h.as_str()) == header("Host")) {
        return reply(request, 403, "text/plain", "Local requests only");
    }
    match (request.method(), request.url()) {
        (&Method::Get, "/" | "/api-monitor" | "/chat") => reply(
            request,
            200,
            "text/html; charset=utf-8",
            &std::fs::read_to_string("web/dist/index.html")?,
        ),
        (&Method::Get, "/api/state") => {
            let body = serde_json::to_string(&*state.lock().unwrap())?;
            reply(request, 200, "application/json", &body)
        }
        (&Method::Get, "/api/logs") => {
            {
                let s = state.lock().unwrap();
                if s.engine.managed {
                    let lines = s.engine.logs.iter().cloned().collect::<Vec<_>>().join("\n");
                    drop(s);
                    return reply(request, 200, "text/plain; charset=utf-8", &lines);
                }
            }
            let mut bytes = Vec::new();
            if let Ok(mut log) = std::fs::File::open("artifacts/llama-server.log") {
                let offset = log.metadata()?.len().saturating_sub(32768);
                log.seek(SeekFrom::Start(offset))?;
                log.take(32768).read_to_end(&mut bytes)?;
                if offset > 0
                    && let Some(end) = bytes.iter().position(|&b| b == b'\n')
                {
                    bytes.drain(..=end);
                }
            }
            let text = String::from_utf8_lossy(&bytes);
            let mut lines: Vec<_> = text
                .lines()
                .rev()
                .filter(|l| {
                    !["/metrics ", "/slots ", "/v1/models "]
                        .iter()
                        .any(|s| l.contains(s))
                })
                .take(300)
                .collect();
            lines.reverse();
            reply(request, 200, "text/plain; charset=utf-8", &lines.join("\n"))
        }
        (&Method::Post, "/api/runs" | "/api/cancel" | "/api/clear" | "/api/model") => {
            if header("Origin").is_some_and(|o| !hosts.iter().any(|h| o == format!("http://{h}")))
                || !header("Content-Type")
                    .is_some_and(|v| v.split(';').next() == Some("application/json"))
            {
                return reply(request, 403, "text/plain", "Local JSON requests only");
            }
            let mut bytes = Vec::new();
            let mut max_json_bytes = 128 * 1024;
            if request.url() == "/api/runs" {
                let s = state.lock().unwrap();
                if let Some(plan) = s.native.as_ref().and_then(|n| n.context_plan) {
                    max_json_bytes = max_json_bytes.max(plan.tokens * 16);
                }
            }
            request
                .as_reader()
                .take(max_json_bytes as u64 + 1)
                .read_to_end(&mut bytes)?;
            if bytes.len() > max_json_bytes {
                return reply(request, 413, "text/plain", "Prompt too long");
            }
            if request.url() != "/api/runs" {
                let body: Value = serde_json::from_slice(&bytes).unwrap_or_default();
                let (code, message) = control(&mut state.lock().unwrap(), request.url(), body);
                return reply(request, code, "text/plain", message);
            }
            let job: Job = match serde_json::from_slice(&bytes) {
                Ok(job) => job,
                Err(_) => return reply(request, 400, "text/plain", "Invalid job"),
            };
            let (code, message) = submit(state, llama, slice, job);
            if code == 202 {
                let id = state.lock().unwrap().next_id;
                reply(
                    request,
                    code,
                    "application/json",
                    &json!({"id":id}).to_string(),
                )
            } else {
                reply(request, code, "text/plain", message)
            }
        }
        _ => reply(request, 404, "text/plain", "Unknown route"),
    }
}

fn control(s: &mut State, path: &str, body: Value) -> (u16, &'static str) {
    match path {
        "/api/cancel" => {
            let id = body["id"].as_u64();
            if let Some(r) = s
                .running
                .iter_mut()
                .find(|r| Some(r.id) == id && r.mode == Mode::Model)
            {
                r.cancelled = true;
            } else if let Some(i) = s
                .waiting
                .iter()
                .position(|pending| Some(pending.run.id) == id)
            {
                let mut run = s.waiting.remove(i).unwrap().run;
                run.cancelled = true;
                run.elapsed_ms = Some(now_ms().saturating_sub(run.started));
                s.history.push_front(run);
                s.history.truncate(48);
                s.upstream.queued = Some(s.waiting.len() as u64);
            } else {
                return (409, "This request is no longer running");
            }
        }
        "/api/clear" => s.history.clear(),
        "/api/model" => {
            if !s.engine.managed {
                return (409, "The server is externally managed");
            }
            if !s.running.is_empty()
                || s.dispatching
                || s.upstream.busy_slots.unwrap_or_default() > 0
                || s.upstream.queued.unwrap_or_default() > 0
            {
                return (409, "Wait for inference to finish");
            }
            let Some(load) = body["load"].as_bool() else {
                return (400, "Expected load flag");
            };
            let checkpoint = if let Some(value) = body.get("checkpoint") {
                let Some(native) = s.native.as_ref() else {
                    return (400, "Checkpoint selection requires native Qwen");
                };
                if !load || s.engine.wanted || s.engine.running {
                    return (409, "Select a checkpoint after unloading");
                }
                let Some(choice) = native
                    .checkpoints
                    .iter()
                    .find(|c| Some(c.name) == value.as_str())
                else {
                    return (400, "Unknown checkpoint");
                };
                Some((choice.name, choice.path.clone()))
            } else {
                None
            };
            let placement = if body.get("cache_layout").is_some()
                || body.get("expert_slots").is_some()
                || body.get("expert_host_mib").is_some()
                || body.get("vram_reserve_mib").is_some()
                || body.get("overlap_transfers").is_some()
            {
                let Some(n) = &s.native else {
                    return (400, "Expert settings require native Qwen");
                };
                if !load || s.engine.wanted || s.engine.running {
                    return (409, "Choose expert settings before loading");
                }
                let slots = match body.get("expert_slots") {
                    None => n.requested_slots,
                    Some(Value::String(v)) if v == "adaptive" => SlotCount::Adaptive,
                    Some(Value::String(v)) if v == "auto" => SlotCount::Auto,
                    Some(v) => match v.as_u64().and_then(|u| usize::try_from(u).ok()) {
                        Some(count) => SlotCount::Fixed(count),
                        None => return (400, "Expected adaptive, auto or an integer slot count"),
                    },
                };
                let mib = |key: &str, old: Option<u32>| match body.get(key) {
                    None => Some(old),
                    Some(Value::Null) => Some(None),
                    Some(v) => v.as_u64().and_then(|u| u32::try_from(u).ok()).map(Some),
                };
                let Some(host) = mib("expert_host_mib", n.expert_host_mib) else {
                    return (400, "Invalid host expert budget");
                };
                let Some(reserve) = mib("vram_reserve_mib", n.reserve_mib) else {
                    return (400, "Invalid VRAM reserve");
                };
                let layout = match body.get("cache_layout") {
                    None => n.cache_layout,
                    Some(v) => match v.as_str().and_then(|v| v.parse::<CacheLayout>().ok()) {
                        Some(l) => l,
                        _ => {
                            return (
                                400,
                                "Expected a valid uniform, profiled, resident or tiered layout for this slot budget",
                            );
                        }
                    },
                };
                if slots.validate(layout, reserve).is_err()
                    || n.prefill_routing
                        .validate(n.gpu_route_layers, slots.minimum())
                        .is_err()
                {
                    return (
                        400,
                        "Invalid slot count, reserve or routing for this layout",
                    );
                }
                let overlap = match body.get("overlap_transfers") {
                    None => n.overlap_transfers,
                    Some(Value::Bool(b)) => *b,
                    _ => return (400, "Expected a boolean for overlap_transfers"),
                };
                if overlap
                    && (n.expert_kernel != ExpertKernel::Matrix
                        || n.gpu_route_layers == 0
                        || n.prefill_routing == PrefillRouting::Cpu)
                {
                    return (
                        400,
                        "Transfer overlap requires matrix experts and GPU prompt routing",
                    );
                }
                Some((layout, overlap, slots, host, reserve))
            } else {
                None
            };
            let concurrency = if let Some(value) = body.get("max_running") {
                if s.native.is_none() {
                    return (400, "Concurrency selection requires native Qwen");
                }
                if !load || s.engine.wanted || s.engine.running {
                    return (409, "Choose concurrency before loading");
                }
                match value {
                    Value::String(v) if v == "auto" => Some(Concurrency::Auto),
                    Value::Number(n) => match n.to_string().parse::<Concurrency>() {
                        Ok(v) => Some(v),
                        Err(_) => return (400, "Expected max_running auto or 1..8"),
                    },
                    _ => return (400, "Expected max_running auto or 1..8"),
                }
            } else {
                None
            };
            let target_rows = if let Some(value) = body.get("target_rows") {
                let Some(native) = &s.native else {
                    return (400, "Target rows require native Qwen");
                };
                if !load || s.engine.wanted || s.engine.running {
                    return (409, "Choose target rows before loading");
                }
                if concurrency.unwrap_or(native.requested_running) == Concurrency::Single {
                    return (400, "Target rows require continuous batching");
                }
                match value {
                    Value::String(s) if s == "auto" => Some(TargetRows::Auto),
                    Value::Number(n) => match n.to_string().parse::<TargetRows>() {
                        Ok(rows) => Some(rows),
                        Err(_) => return (400, "Expected target_rows auto or 8..32"),
                    },
                    _ => return (400, "Expected target_rows auto or 8..32"),
                }
            } else {
                None
            };
            let kv_host_mib = if let Some(value) = body.get("kv_host_mib") {
                if s.native.is_none() {
                    return (400, "Host KV requires native Qwen");
                }
                if !load || s.engine.wanted || s.engine.running {
                    return (409, "Choose host KV before loading");
                }
                match value.as_u64().and_then(|n| u32::try_from(n).ok()) {
                    Some(mib) => Some(mib),
                    None => return (400, "Expected a non-negative integer for kv_host_mib"),
                }
            } else {
                None
            };
            let pool_toggle = |key: &'static str| {
                let Some(value) = body.get(key) else {
                    return Ok(None);
                };
                let Some(native) = &s.native else {
                    return Err((400, "Pool options require native Qwen"));
                };
                if !load || s.engine.wanted || s.engine.running {
                    return Err((409, "Choose pool options before loading"));
                }
                if concurrency.unwrap_or(native.requested_running) == Concurrency::Single {
                    return Err((400, "Pool options require continuous batching"));
                }
                value
                    .as_bool()
                    .map(Some)
                    .ok_or((400, "Expected a boolean pool option"))
            };
            let elastic_experts = match pool_toggle("elastic_experts") {
                Ok(value) => value,
                Err(err) => return err,
            };
            let share_prefixes = match pool_toggle("share_prefixes") {
                Ok(value) => value,
                Err(err) => return err,
            };
            let kv_migration = if let Some(value) = body.get("kv_migration") {
                let Some(native) = &s.native else {
                    return (400, "KV migration requires native Qwen");
                };
                if !load || s.engine.wanted || s.engine.running {
                    return (409, "Choose KV migration before loading");
                }
                if kv_host_mib.unwrap_or(native.kv_host_mib) == 0
                    || concurrency.unwrap_or(native.requested_running) == Concurrency::Single
                {
                    return (400, "KV migration requires a continuous pool with host KV");
                }
                let Some(enabled) = value.as_bool() else {
                    return (400, "Expected a boolean for kv_migration");
                };
                let selected = checkpoint.as_ref().map(|c| c.0).or(native.checkpoint);
                if enabled
                    && native
                        .checkpoints
                        .iter()
                        .any(|c| Some(c.name) == selected && !c.supports_kv_migration)
                {
                    return (400, "KV migration requires sparse attention");
                }
                Some(enabled)
            } else {
                None
            };
            let kv_cache = if let Some(value) = body.get("kv_cache") {
                if s.native.is_none() {
                    return (400, "KV precision requires native Qwen");
                }
                if !load || s.engine.wanted || s.engine.running {
                    return (409, "Choose KV precision before loading");
                }
                match value.as_str().and_then(|v| v.parse::<KvCache>().ok()) {
                    Some(format) => Some(format),
                    None => return (400, "Expected kv_cache f32, f16, int8 or int4"),
                }
            } else {
                None
            };
            let draft_head = if let Some(value) = body.get("draft_head") {
                if !load || s.engine.wanted || s.engine.running {
                    return (409, "Choose draft scoring before loading");
                }
                if !s.native.as_ref().is_some_and(|n| n.dflash) {
                    return (400, "Draft scoring requires native DFlash");
                }
                match value.as_str().and_then(|v| v.parse::<DraftHead>().ok()) {
                    Some(mode) => Some(mode),
                    None => return (400, "Expected draft_head separate, paired or gpu"),
                }
            } else {
                None
            };
            let batch_drafts = if let Some(value) = body.get("batch_drafts") {
                let Some(native) = s.native.as_ref() else {
                    return (400, "Draft batching requires native Qwen");
                };
                if !load || s.engine.wanted || s.engine.running {
                    return (409, "Choose draft batching before loading");
                }
                if !native.dflash
                    || concurrency.unwrap_or(native.requested_running) == Concurrency::Single
                {
                    return (400, "Draft batching requires continuous DFlash");
                }
                let Some(enabled) = value.as_bool() else {
                    return (400, "Expected a boolean for batch_drafts");
                };
                Some(enabled)
            } else {
                None
            };
            if let Some(request) = body.get("context") {
                let Some(native) = s.native.as_mut() else {
                    return (400, "Context selection requires native Qwen");
                };
                if !load || s.engine.wanted || s.engine.running {
                    return (409, "Set the context when loading an unloaded model");
                }
                let context = match request {
                    Value::String(v) if v == "auto" => ContextSize::Auto,
                    Value::Number(n) => match n.to_string().parse::<ContextSize>() {
                        Ok(size) => size,
                        Err(_) => return (400, "Invalid context token count"),
                    },
                    _ => return (400, "Expected auto or an integer token count"),
                };
                native.requested_context = context;
                native.context_length = context.fixed();
            }
            if let Some((name, path)) = checkpoint {
                let native = s.native.as_mut().unwrap();
                native.dir = path;
                native.checkpoint = Some(name);
            }
            if let Some((layout, overlap, slots, host, reserve)) = placement {
                let n = s.native.as_mut().unwrap();
                n.cache_layout = layout;
                n.overlap_transfers = overlap;
                n.requested_slots = slots;
                n.slots = slots.minimum();
                n.expert_host_mib = host;
                n.reserve_mib = reserve;
            }
            if let Some(mode) = concurrency {
                s.native.as_mut().unwrap().set_running(mode);
            }
            if let Some(enabled) = share_prefixes {
                s.native.as_mut().unwrap().share_prefixes = enabled;
            }
            if let Some(enabled) = elastic_experts {
                s.native.as_mut().unwrap().elastic_experts = enabled;
            }
            if let Some(enabled) = kv_migration {
                s.native.as_mut().unwrap().kv_migration = enabled;
            }
            if let Some(mib) = kv_host_mib {
                s.native.as_mut().unwrap().kv_host_mib = mib;
            }
            if let Some(format) = kv_cache {
                s.native.as_mut().unwrap().kv_cache = format;
            }
            if let Some(rows) = target_rows {
                s.native.as_mut().unwrap().target_rows = rows;
            }
            if let Some(enabled) = batch_drafts {
                s.native.as_mut().unwrap().batch_drafts = enabled;
            }
            if let Some(mode) = draft_head {
                s.native.as_mut().unwrap().draft_head = mode;
            }
            s.engine.wanted = load;
        }
        _ => return (404, "Unknown action"),
    }
    (200, "OK")
}

fn reply(request: Request, code: u16, mime: &str, text: &str) -> CliResult<()> {
    let response = Response::from_string(text)
        .with_status_code(code)
        .with_header(Header::from_bytes("Content-Type", mime).unwrap())
        .with_header(Header::from_bytes("Cache-Control", "no-store").unwrap());
    Ok(request.respond(response)?)
}

fn submit(
    state: &Shared,
    llama: &Llama,
    slice: &std::path::Path,
    mut job: Job,
) -> (u16, &'static str) {
    let mut s = state.lock().unwrap();
    let continuous = job.mode == Mode::Model && s.native.as_ref().is_some_and(|n| n.pool.is_some());
    if (!s.running.is_empty() || s.dispatching) && (!continuous || !s.dispatching) {
        return (409, "A test is already running");
    }
    if continuous && s.waiting.len() >= 16 {
        return (429, "Native queue full");
    }
    if let Some(id) = &job.session_id {
        if job.mode != Mode::Model || s.native.is_none() {
            return (400, "Named sessions require native Qwen");
        }
        if !portable_moe::qwen::valid_session_id(id) {
            return (
                400,
                "Use 1 to 64 letters, digits, dots, underscores or hyphens for session_id",
            );
        }
        job.cache_prompt.get_or_insert(true);
    }
    if !job.messages.is_empty() {
        if job
            .messages
            .iter()
            .any(|m| !matches!(m.role.as_str(), "system" | "user" | "assistant"))
            || job.messages.last().unwrap().role != "user"
        {
            return (400, "Invalid conversation");
        }
        job.prompt = job.messages.last().unwrap().content.clone();
    } else {
        job.messages.push(Message {
            role: "user".into(),
            content: job.prompt.clone(),
        });
    }
    let model = match job.mode {
        Mode::Model if job.prompt.trim().is_empty() => return (400, "Enter a prompt"),
        Mode::Model => match s.upstream.model.clone() {
            Some(id) => id,
            None => return (503, "Model server is offline"),
        },
        Mode::Expert if !slice.is_file() => return (503, "Fetch the Qwen expert slice first"),
        Mode::Expert => "Qwen4-35B-A3B · L0 E0".into(),
    };
    let draft = job.draft.unwrap_or(DraftMode::Fixed(0));
    if job.expert_kernel.is_some() && (job.mode != Mode::Model || s.native.is_none()) {
        return (400, "Expert kernels require native Qwen");
    }
    if job.expert_kernel == Some(ExpertKernel::Matrix)
        && !s
            .native
            .as_ref()
            .is_some_and(|n| n.expert_kernel == ExpertKernel::Matrix)
    {
        return (400, "Start the native console with --expert-kernel matrix");
    }
    if job.cpu_expert_layers > portable_moe::qwen::LAYERS
        || (job.cpu_expert_layers > 0 && (job.mode != Mode::Model || s.native.is_none()))
    {
        return (
            400,
            "CPU expert layers require native Qwen and a value from 0 to 40",
        );
    }
    if draft == DraftMode::Auto
        && (job.mode != Mode::Model || !s.native.as_ref().is_some_and(|n| n.dflash))
    {
        return (400, "Auto drafting requires a native model with DFlash 2");
    }
    if (job.draft_vocab.is_some() || job.verify_window.is_some())
        && (draft == DraftMode::Fixed(0)
            || job.mode != Mode::Model
            || !s.native.as_ref().is_some_and(|n| n.dflash))
    {
        return (
            400,
            "Draft vocabulary and verification windows require native DFlash 2 with draft auto or 1..7",
        );
    }
    let local = s.native.as_ref().and_then(|n| n.model.clone());
    let input = if job.mode == Mode::Model && s.native.is_some() {
        if !s.engine.wanted || local.is_none() {
            return (503, "Native model unavailable");
        }
        if job.temperature.unwrap_or_default() != 0. {
            return (400, "Native generation requires temperature 0");
        }
        let native = s.native.as_ref().unwrap();
        if draft.max_tokens(native.dflash).is_err() {
            return (400, "Expected draft auto or 0..7");
        }
        let policy = *job.cache_policy.get_or_insert(native.cache_policy);
        let experts = *job.expert_kernel.get_or_insert(native.expert_kernel);
        if native.dflash && draft != DraftMode::Fixed(0) {
            job.draft_vocab.get_or_insert(native.draft_vocab);
            job.verify_window.get_or_insert(native.verify_window);
        }
        let context = native.context_length;
        if !continuous {
            s.upstream.busy_slots = Some(1);
            s.upstream.slots[0] = json!({"id":0,"busy":true,"ctx":context,"task":s.next_id+1,
            "tokens":0,"processed":0,"cached":0,"decoded":0,"speculative":matches!(draft, DraftMode::Fixed(1..))});
        }
        json!({"model":model,"messages":job.messages,"cache_policy":policy,"expert_kernel":experts,
            "cpu_expert_layers":job.cpu_expert_layers,"temperature":0,"draft":draft,
            "draft_vocab":job.draft_vocab,"verify_window":job.verify_window,
            "profile":job.profile,"session_id":job.session_id,"cache_prompt":job.cache_prompt.unwrap_or(false),
            "max_tokens":job.max_tokens.unwrap_or(96).clamp(1,4096)})
    } else if job.mode == Mode::Model {
        json!({"model":model,"messages":job.messages,"stream":true,
        "temperature":job.temperature.unwrap_or_default().clamp(0.,2.), "seed":42,
        "max_tokens":job.max_tokens.unwrap_or(96).clamp(1,4096),"cache_prompt":job.cache_prompt.unwrap_or(false),
        "timings_per_token":true,"chat_template_kwargs":{"reasoning_effort":"off"}})
    } else {
        Value::Null
    };
    s.next_id += 1;
    let run = Run {
        id: s.next_id,
        slot: None,
        mode: job.mode,
        model: model.clone(),
        started: now_ms(),
        elapsed_ms: None,
        prompt: job.prompt.clone(),
        output: String::new(),
        native: None,
        samples: Vec::new(),
        timings: None,
        error: None,
        cancelled: false,
        input: input.clone(),
    };
    if continuous {
        s.waiting.push_back(Pending { run, job });
        s.upstream.queued = Some(s.waiting.len() as u64);
        if !s.dispatching {
            s.dispatching = true;
            native::dispatch(state.clone(), local.unwrap());
        }
        return (202, "Queued");
    }
    s.running.push(run);
    drop(s);
    let (state, llama, slice) = (state.clone(), llama.clone(), slice.to_owned());
    thread::spawn(move || {
        let start = std::time::Instant::now();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job.mode {
            Mode::Model if local.is_some() => native::generate(&state, local.unwrap(), &job),
            Mode::Model => llama.generate(input, |content, timings| {
                if let Some(run) = state.lock().unwrap().running.first_mut() {
                    if run.cancelled {
                        return false;
                    }
                    run.output.push_str(content);
                    if timings.is_some() {
                        run.timings = timings;
                    }
                }
                true
            }),
            Mode::Expert => qwen::run(&slice, |sample| {
                if let Some(run) = state.lock().unwrap().running.first_mut() {
                    run.samples.push(json!(sample));
                }
            }),
        }));
        let mut s = state.lock().unwrap();
        if let Some(mut run) = s.running.pop() {
            run.elapsed_ms = Some(start.elapsed().as_millis() as u64);
            run.error = match result {
                _ if run.cancelled => None,
                Ok(r) => r.err().map(|e| e.to_string()),
                Err(_) => Some("Runtime panicked during the test; see console log".into()),
            };
            if s.native.is_some() && run.mode == Mode::Model {
                native::finish(&mut s, &run);
            }
            s.history.push_front(run);
            s.history.truncate(48);
        }
    });
    (202, "Started")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_launch_options_require_the_native_engine() {
        for args in [
            vec!["--max-running", "2"],
            vec!["--native", "--max-running", "0"],
            vec!["--native", "--max-running", "9"],
        ] {
            let err = serve(args.into_iter().map(str::to_owned).collect()).unwrap_err();
            assert_eq!(err.to_string(), "use --max-running auto|1..8 with --native");
        }
        for flag in ["--short-windows", "--start-unloaded"] {
            let err = serve(vec![flag.into()]).unwrap_err();
            assert_eq!(err.to_string(), format!("use {flag} with --native"));
        }
        assert!(!native::Native::default().short_windows);
        let err = serve(vec!["--kv-cache".into(), "f16".into()]).unwrap_err();
        assert_eq!(err.to_string(), "use --kv-cache with --native");
        let err = serve(vec!["--context".into(), "auto".into()]).unwrap_err();
        assert_eq!(err.to_string(), "use --context with --native");
    }

    #[test]
    fn stop_by_id_preserves_other_jobs_and_blocks_unload_until_idle() {
        let mut state = State::default();
        state.engine.managed = true;
        state.dispatching = true;
        let make = |id| Run {
            id,
            mode: Mode::Model,
            model: String::new(),
            started: now_ms(),
            slot: None,
            elapsed_ms: None,
            prompt: String::new(),
            output: String::new(),
            timings: None,
            native: None,
            samples: vec![],
            error: None,
            cancelled: false,
            input: Value::Null,
        };
        state.running = vec![make(1), make(2), make(5)];
        for id in 3..=4 {
            state.waiting.push_back(Pending {
                run: make(id),
                job: serde_json::from_value(json!({"mode":"model"})).unwrap(),
            });
        }
        assert_eq!(
            control(&mut state, "/api/model", json!({"load":false})).0,
            409
        );
        for id in [2, 4] {
            assert_eq!(control(&mut state, "/api/cancel", json!({"id":id})).0, 200);
        }
        assert!(!state.running[0].cancelled);
        assert!(state.running[1].cancelled);
        assert_eq!(state.waiting[0].run.id, 3);
        assert_eq!(state.upstream.queued, Some(1));
        assert!(state.history[0].cancelled);
        assert_eq!(control(&mut state, "/api/cancel", json!({"id":4})).0, 409);
    }

    #[test]
    fn model_selection_is_atomic_and_local() {
        let mut s = State::default();
        s.engine.managed = true;
        s.native = Some(native::Native {
            checkpoints: vec![native::CheckpointChoice {
                name: "Qwen3.6-35B-A3B",
                architecture: "qwen35moe",
                supports_kv_migration: false,
                bytes: 10,
                path: "private/checkpoint.gguf".into(),
            }],
            ..Default::default()
        });
        let request = json!({"load":true,"checkpoint":"Qwen3.6-35B-A3B"});
        let mut incompatible = request.clone();
        incompatible["kv_migration"] = json!(true);
        incompatible["kv_host_mib"] = json!(32);
        incompatible["max_running"] = json!(2);
        assert_eq!(control(&mut s, "/api/model", incompatible).0, 400);
        assert_eq!(
            control(
                &mut s,
                "/api/model",
                json!({"load":true,"checkpoint":"private/checkpoint.gguf"})
            )
            .0,
            400
        );
        assert_eq!(
            control(
                &mut s,
                "/api/model",
                json!({"load":true,"checkpoint":"Qwen3.6-35B-A3B","context":1})
            )
            .0,
            400
        );
        assert!(s.native.as_ref().unwrap().checkpoint.is_none());
        assert_eq!(control(&mut s, "/api/model", request.clone()).0, 200);
        let n = s.native.as_ref().unwrap();
        assert_eq!(n.dir, PathBuf::from("private/checkpoint.gguf"));
        assert_eq!(n.checkpoint, Some("Qwen3.6-35B-A3B"));
        assert!(!serde_json::to_string(&n).unwrap().contains("private/"));
        assert_eq!(control(&mut s, "/api/model", request).0, 409);
    }

    #[test]
    fn expert_layout_and_overlap_are_load_only() {
        let mut s = State::default();
        s.engine.managed = true;
        s.native = Some(native::Native {
            requested_slots: SlotCount::Fixed(120),
            ..Default::default()
        });
        let payload = json!({"load":true,"cache_layout":"resident","overlap_transfers":true});
        assert_eq!(control(&mut s, "/api/model", payload.clone()).0, 400);
        let n = s.native.as_mut().unwrap();
        assert_eq!(n.cache_layout, CacheLayout::Uniform);
        n.gpu_route_layers = 40;
        n.expert_kernel = ExpertKernel::Matrix;
        assert_eq!(control(&mut s, "/api/model", payload.clone()).0, 200);
        assert_eq!(
            s.native.as_ref().unwrap().cache_layout,
            CacheLayout::Resident
        );
        assert!(s.native.as_ref().unwrap().overlap_transfers);
        assert_eq!(control(&mut s, "/api/model", payload).0, 409);
    }
    #[test]
    fn expert_budgets_are_validated_together() {
        let mut s = State::default();
        s.engine.managed = true;
        s.native = Some(native::Native::default());
        for invalid in [
            json!({"expert_slots":"adaptive","vram_reserve_mib":1}),
            json!({"expert_host_mib":-1}),
            json!({"expert_slots":31,"cache_layout":"resident"}),
            json!({"expert_slots":257}),
        ] {
            let mut body = invalid;
            body["load"] = json!(true);
            assert_eq!(control(&mut s, "/api/model", body).0, 400);
            assert_eq!(
                s.native.as_ref().unwrap().requested_slots,
                SlotCount::default()
            );
        }
        let valid = json!({"load":true,"expert_slots":"adaptive","cache_layout":"tiered","expert_host_mib":10000});
        assert_eq!(control(&mut s, "/api/model", valid.clone()).0, 200);
        let n = s.native.as_ref().unwrap();
        assert_eq!(n.requested_slots, SlotCount::Adaptive);
        assert_eq!(n.expert_host_mib, Some(10000));
        assert_eq!(n.cache_layout, CacheLayout::Tiered);
        assert_eq!(control(&mut s, "/api/model", valid).0, 409);
    }
    #[test]
    fn elastic_experts_require_an_unloaded_pool() {
        let mut s = State::default();
        s.engine.managed = true;
        s.native = Some(native::Native::default());
        let set = |s: &mut State, slots: usize, v: Value| {
            control(
                s,
                "/api/model",
                json!({"load":true,"max_running":slots,"elastic_experts":v}),
            )
            .0
        };
        assert_eq!(set(&mut s, 1, json!(true)), 400);
        assert_eq!(set(&mut s, 2, json!("auto")), 400);
        assert!(!s.native.as_ref().unwrap().elastic_experts);
        assert_eq!(
            control(
                &mut s,
                "/api/model",
                json!({"load":true,"max_running":2,"elastic_experts":true,"share_prefixes":"true"})
            )
            .0,
            400
        );
        assert!(!s.native.as_ref().unwrap().elastic_experts);
        assert_eq!(
            control(
                &mut s,
                "/api/model",
                json!({"load":true,"max_running":2,"elastic_experts":true,"share_prefixes":true})
            )
            .0,
            200
        );
        assert!(s.native.as_ref().unwrap().share_prefixes);
        assert_eq!(set(&mut s, 2, json!(false)), 409);
        assert!(s.native.as_ref().unwrap().elastic_experts);
    }

    #[test]
    fn migration_requires_an_unloaded_host_backed_pool() {
        let mut s = State::default();
        s.engine.managed = true;
        s.native = Some(native::Native::default());
        let set = |s: &mut State, slots: usize, host: u32, v: Value| {
            control(
                s,
                "/api/model",
                json!({"load":true,"max_running":slots,"kv_host_mib":host,"kv_migration":v}),
            )
            .0
        };
        assert_eq!(set(&mut s, 2, 0, json!(true)), 400);
        assert_eq!(set(&mut s, 1, 32, json!(true)), 400);
        assert_eq!(set(&mut s, 2, 32, json!("on")), 400);
        assert_eq!(s.native.as_ref().unwrap().kv_host_mib, 0);
        assert_eq!(set(&mut s, 2, 32, json!(true)), 200);
        assert_eq!(set(&mut s, 2, 32, json!(false)), 409);
        assert!(s.native.as_ref().unwrap().kv_migration);
    }

    #[test]
    fn host_kv_requires_a_stopped_native_model() {
        assert_eq!(
            serve(vec!["--kv-host-mib".into(), "64".into()])
                .unwrap_err()
                .to_string(),
            "use --kv-host-mib with --native"
        );
        let mut s = State::default();
        s.engine.managed = true;
        let set = |s: &mut State, v: Value| {
            control(s, "/api/model", json!({"load":true, "kv_host_mib":v})).0
        };
        assert_eq!(set(&mut s, json!(64)), 400);
        s.native = Some(native::Native::default());
        for bad in [
            json!(-1),
            json!(1.5),
            json!("64"),
            json!(1u64 << 32),
            Value::Null,
        ] {
            assert_eq!(set(&mut s, bad), 400);
        }
        assert_eq!(
            control(
                &mut s,
                "/api/model",
                json!({"load":true,"kv_host_mib":32,"context":1})
            )
            .0,
            400
        );
        assert_eq!(s.native.as_ref().unwrap().kv_host_mib, 0);
        assert_eq!(set(&mut s, json!(32)), 200);
        assert_eq!(set(&mut s, json!(0)), 409);
        assert_eq!(s.native.as_ref().unwrap().kv_host_mib, 32);
        s.engine.wanted = false;
        assert_eq!(set(&mut s, json!(0)), 200);
        assert_eq!(s.native.as_ref().unwrap().kv_host_mib, 0);
    }

    #[test]
    fn kv_cache_selection_is_atomic_and_load_only() {
        let mut s = State::default();
        s.engine.managed = true;
        let set =
            |s: &mut State, v: Value| control(s, "/api/model", json!({"load":true,"kv_cache":v})).0;
        assert_eq!(set(&mut s, json!("int8")), 400);
        s.native = Some(native::Native::default());
        for bad in [json!(true), json!("auto"), json!(8), Value::Null] {
            assert_eq!(set(&mut s, bad), 400);
        }
        assert_eq!(
            control(
                &mut s,
                "/api/model",
                json!({"load":true,"kv_cache":"int8","context":1})
            )
            .0,
            400
        );
        assert_eq!(
            control(
                &mut s,
                "/api/model",
                json!({"load":false,"kv_cache":"int8"})
            )
            .0,
            409
        );
        assert!(!s.engine.wanted);
        assert_eq!(s.native.as_ref().unwrap().kv_cache, KvCache::F32);
        for mode in [KvCache::Int4, KvCache::Int8, KvCache::F16, KvCache::F32] {
            s.engine.wanted = false;
            assert_eq!(set(&mut s, json!(mode)), 200);
            assert_eq!(set(&mut s, json!("int8")), 409);
            assert_eq!(s.native.as_ref().unwrap().kv_cache, mode);
        }
    }

    #[test]
    fn draft_head_selection_is_validated_before_loading() {
        let mut s = State::default();
        s.engine.managed = true;
        s.native = Some(native::Native::default());
        let set = |s: &mut State, v: Value| {
            control(s, "/api/model", json!({"load":true,"draft_head":v})).0
        };
        assert_eq!(set(&mut s, json!("gpu")), 400);
        s.native.as_mut().unwrap().dflash = true;
        for bad in [json!(true), json!("auto"), json!(7)] {
            assert_eq!(set(&mut s, bad), 400);
            assert!(!s.engine.wanted);
        }
        for mode in [DraftHead::Gpu, DraftHead::Paired, DraftHead::Separate] {
            s.engine.wanted = false;
            assert_eq!(set(&mut s, json!(mode)), 200);
            assert_eq!(set(&mut s, json!("gpu")), 409);
            assert_eq!(s.native.as_ref().unwrap().draft_head, mode);
        }
    }

    #[test]
    fn draft_batching_requires_a_stopped_continuous_drafter() {
        let mut s = State::default();
        s.engine.managed = true;
        s.native = Some(native::Native {
            batch_drafts: true,
            ..Default::default()
        });
        let set = |s: &mut State, slots: usize, value: Value| {
            control(
                s,
                "/api/model",
                json!({"load":true,"max_running":slots,"batch_drafts":value}),
            )
            .0
        };
        assert_eq!(set(&mut s, 2, json!(false)), 400);
        s.native.as_mut().unwrap().dflash = true;
        assert_eq!(set(&mut s, 1, json!(false)), 400);
        assert_eq!(set(&mut s, 2, json!(0)), 400);
        assert!(s.native.as_ref().unwrap().batch_drafts && !s.engine.wanted);
        assert_eq!(set(&mut s, 2, json!(false)), 200);
        assert_eq!(set(&mut s, 2, json!(true)), 409);
        assert!(!s.native.as_ref().unwrap().batch_drafts);
        s.engine.wanted = false;
        assert_eq!(set(&mut s, 2, json!(true)), 200);
        assert!(s.native.as_ref().unwrap().batch_drafts);
    }

    #[test]
    fn shared_target_rows_require_a_stopped_continuous_engine() {
        let mut state = State::default();
        state.engine.managed = true;
        state.native = Some(native::Native {
            target_rows: TargetRows::Fixed(8),
            ..Default::default()
        });
        let set = |s: &mut State, n: Value| {
            control(
                s,
                "/api/model",
                json!({"load":true,"max_running":"auto","target_rows":n}),
            )
            .0
        };
        assert_eq!(
            control(
                &mut state,
                "/api/model",
                json!({"load":true,"max_running":1,"target_rows":16})
            )
            .0,
            400
        );
        for invalid in [json!(7), json!(33), json!("16"), json!(8.5), json!(null)] {
            assert_eq!(set(&mut state, invalid), 400);
            let n = state.native.as_ref().unwrap();
            assert_eq!(n.target_rows, TargetRows::Fixed(8));
            assert!(!n.automatic_running && !state.engine.wanted);
        }
        assert_eq!(set(&mut state, json!(32)), 200);
        assert_eq!(
            state.native.as_ref().unwrap().target_rows,
            TargetRows::Fixed(32)
        );
        assert_eq!(set(&mut state, json!(8)), 409);
        assert_eq!(
            state.native.as_ref().unwrap().target_rows,
            TargetRows::Fixed(32)
        );
        state.engine.wanted = false;
        assert_eq!(set(&mut state, json!("auto")), 200);
        assert_eq!(state.native.as_ref().unwrap().target_rows, TargetRows::Auto);
        assert_eq!(
            serde_json::to_value(&state).unwrap()["native"]["target_rows"],
            "auto"
        );
    }

    #[test]
    fn concurrency_is_validated_before_load() {
        let mut state = State::default();
        state.engine.managed = true;
        let set = |s: &mut State, n: Value| {
            control(s, "/api/model", json!({"load":true, "max_running":n})).0
        };
        assert_eq!(set(&mut state, json!("auto")), 400);
        state.native = Some(native::Native::default());
        for invalid in [json!(0), json!(9), json!(2.5), json!("3"), json!(false)] {
            assert_eq!(set(&mut state, invalid), 400);
            assert!(!state.engine.wanted);
        }
        assert_eq!(set(&mut state, json!(4)), 200);
        assert_eq!(set(&mut state, json!("auto")), 409);
        assert_eq!(state.native.as_ref().unwrap().max_running, 4);
        state.engine.wanted = false;
        assert_eq!(set(&mut state, json!("auto")), 200);
        assert!(state.native.as_ref().unwrap().automatic_running);
    }

    #[test]
    fn context_selection_only_changes_an_unloaded_native_engine() {
        let mut state = State::default();
        state.engine.managed = true;
        let set = |s: &mut State, context: Value| {
            control(s, "/api/model", json!({"load":true, "context":context})).0
        };
        assert_eq!(set(&mut state, json!("auto")), 400);
        state.native = Some(native::Native::default());
        for invalid in [json!(0), json!(4096.5), json!(true), json!("4096")] {
            assert_eq!(set(&mut state, invalid), 400);
            assert!(!state.engine.wanted);
        }
        assert_eq!(set(&mut state, json!(33_011)), 200);
        assert_eq!(state.native.as_ref().unwrap().context_length, Some(33_011));
        assert_eq!(set(&mut state, json!("auto")), 409);
        state.engine.wanted = false;
        state.engine.running = true;
        assert_eq!(set(&mut state, json!("auto")), 409);
        state.engine.running = false;
        assert_eq!(set(&mut state, json!("auto")), 200);
        let config = state.native.as_ref().unwrap();
        assert_eq!(config.requested_context, ContextSize::Auto);
        assert_eq!(config.context_length, None);
    }

    #[test]
    fn reject_invalid_session_requests_before_dispatch() {
        let state = Shared::default();
        for (local, mode, id) in [
            (false, "model", "a"),
            (true, "expert", "a"),
            (true, "model", ""),
            (true, "model", "a b"),
        ] {
            state.lock().unwrap().native = local.then(native::Native::default);
            let job = serde_json::from_value(json!({"mode":mode,"prompt":"test","session_id":id}))
                .unwrap();
            let response = submit(&state, &Llama::new(8743), std::path::Path::new(""), job);
            assert_eq!(response.0, 400);
            assert!(state.lock().unwrap().running.is_empty());
        }
    }

    #[test]
    fn draft_controls_only_apply_to_neural_proposals() {
        let state = Shared::default();
        state.lock().unwrap().upstream.model = Some("test".into());
        for (local, dflash, draft) in [(false, false, 7), (true, false, 7), (true, true, 0)] {
            state.lock().unwrap().native = local.then(|| native::Native {
                dflash,
                ..Default::default()
            });
            for (field, value) in [("draft_vocab", "reduced"), ("verify_window", "adaptive")] {
                let job = serde_json::from_value(json!({
                    "mode":"model","prompt":"test","draft":draft,(field):value
                }))
                .unwrap();
                let response = submit(&state, &Llama::new(8743), std::path::Path::new(""), job);
                assert_eq!(response.0, 400);
                assert!(response.1.contains("DFlash 2"));
                assert!(state.lock().unwrap().running.is_empty());
            }
        }
    }

    #[test]
    fn matrix_experts_require_an_enabled_native_engine() {
        let state = Shared::default();
        state.lock().unwrap().upstream.model = Some("test".into());
        for local in [false, true] {
            state.lock().unwrap().native = local.then(native::Native::default);
            let job = serde_json::from_value(
                json!({"mode":"model","prompt":"test","expert_kernel":"matrix"}),
            )
            .unwrap();
            let response = submit(&state, &Llama::new(8743), std::path::Path::new(""), job);
            assert_eq!(response.0, 400);
            assert!(state.lock().unwrap().running.is_empty());
        }
    }

    #[test]
    fn reject_unsupported_cpu_layers_before_dispatch() {
        let state = Shared::default();
        state.lock().unwrap().upstream.model = Some("test".into());
        for (native, layers) in [(false, 1), (true, 41)] {
            state.lock().unwrap().native = native.then(native::Native::default);
            let job = serde_json::from_value(json!({
                "mode":"model","prompt":"test","cpu_expert_layers":layers
            }))
            .unwrap();
            let response = submit(&state, &Llama::new(8743), std::path::Path::new(""), job);
            assert_eq!(response.0, 400);
            assert!(state.lock().unwrap().running.is_empty());
        }
    }

    #[test]
    fn auto_draft_requires_a_local_drafter_before_dispatch() {
        let state = Shared::default();
        state.lock().unwrap().upstream.model = Some("test".into());
        let llama = Llama::new(8743);
        for local in [false, true] {
            if local {
                state.lock().unwrap().native = Some(native::Native::default());
            }
            let job: Job = serde_json::from_value(json!({
                "mode": "model", "prompt": "test", "draft": "auto"
            }))
            .unwrap();
            let response = submit(&state, &llama, std::path::Path::new(""), job);
            assert_eq!(response.0, 400);
            assert!(response.1.contains("DFlash 2"));
            let s = state.lock().unwrap();
            assert!(s.running.is_empty() && s.history.is_empty());
            assert_eq!(s.next_id, 0);
        }
    }
}
