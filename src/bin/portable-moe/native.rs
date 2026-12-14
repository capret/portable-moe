use super::CliResult;
use portable_moe::{
    gpu::Gpu,
    qwen::{
        CacheLayout, CachePolicy, ContextSize, DEFAULT_DIR, DraftHead, DraftMode, DraftVocab,
        ExpertKernel, KvCache, LoadOptions, NativeCheckpoint, PrefillKernel, PrefillRouting,
        SlotCount, VerifyWindow, dense::DenseEngine,
    },
};
use serde_json::json;
use std::{path::PathBuf, time::Instant};

#[derive(serde::Deserialize)]
struct Message {
    role: String,
    content: String,
}

fn read_messages(input: &[u8]) -> CliResult<Vec<Message>> {
    let messages: Vec<Message> = serde_json::from_slice(input)?;
    if messages.is_empty()
        || messages
            .iter()
            .any(|m| !matches!(m.role.as_str(), "user" | "assistant" | "system"))
    {
        return Err("expected a nonempty array of user, assistant or system messages".into());
    }
    Ok(messages)
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> CliResult<()> {
    let mut dir = PathBuf::from(DEFAULT_DIR);
    let mut slots = SlotCount::default();
    let mut reserve_mib = None;
    let mut expert_host_mib = None;
    let mut policy = CachePolicy::default();
    let mut layout = CacheLayout::default();
    let mut kv_cache = KvCache::default();
    let mut kv_host_mib = 0;
    let mut context = ContextSize::default();
    let mut gpu_layers = 0;
    let mut cpu_layers = 0;
    let mut prompt = None;
    let mut messages_file = None;
    let mut tokens = 32;
    let mut draft = None;
    let mut draft_vocab = None;
    let mut draft_head = None;
    let mut verify_window = None;
    let mut dflash = false;
    let mut output = None;
    let mut profile = false;
    let mut host_profile = false;
    let mut batch = None;
    let mut kernel = PrefillKernel::default();
    let mut expert_kernel = ExpertKernel::default();
    let mut short_windows = false;
    let mut overlap_transfers = false;
    let mut routing = PrefillRouting::default();
    let mut moe_flag = None;
    while let Some(flag) = args.next() {
        if !matches!(
            flag.as_str(),
            "--dir" | "--prompt" | "--messages-file" | "--output" | "--tokens" | "--context"
        ) {
            moe_flag = Some(flag.clone());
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
        if flag == "--profile-host" {
            host_profile = true;
            continue;
        }
        if flag == "--profile" {
            profile = true;
            continue;
        }
        if flag == "-h" || flag == "--help" {
            println!(
                "portable-moe native [--dir GGUF_FILE_OR_DIR] [--prompt TEXT | --messages-file FILE.json] [--tokens 32] [--slots adaptive|auto|8..256] [--expert-host-mib N] [--vram-reserve-mib 1024] [--cache-policy lru|adaptive] [--cache-layout uniform|profiled|resident|tiered] [--overlap-transfers] [--gpu-route-layers 0] [--cpu-expert-layers 0] [--dflash] [--draft auto|0..7] [--profile|--profile-host] [--prefill-batch N] [--prefill-kernel standard|tiled|f16|matrix] [--prefill-routing auto|cpu|gpu] [--expert-kernel standard|matrix] [--output FILE.json]\n  --dir selects Qwen4-35B-A3B shards or a supported Qwen3.5/3.6-35B-A3B Q2_K GGUF. DFlash requires Qwen4.\n  Dense Qwen3.8-27B Q3_K_S supports --dir, --prompt or --messages-file, --context, --tokens and --output.\n  --cache-layout profiled, resident or tiered supports an average of 64..256 slots per layer\n  --cache-layout tiered trades extra slots for GPU routing under --expert-host-mib\n  --overlap-transfers interleaves down projection transfers with scalar gate calculations\n  --slots auto sizes the cache after loading. Adaptive scales the reserve with heap size and rebalances at idle. Auto reserves 1024 MiB (minimum 512). Adaptive by default. Use a number for fixed sizing\n  --cpu-expert-layers 0..40 runs first-time singleton misses on CPU in the final N decode layers (experimental, default 0)\n  --draft auto loads DFlash 2 and chooses between neural and greedy steps\n  --prefill-routing auto routes 9–63 rows on packed layers and 512+ rows with matrix experts and all 40 banks. Fully resident matrix layers also handle 64–511 rows. GPU routing requires at least 64 slots on average. Use gpu to force longer chunks onto enabled layers."
            );
            println!(
                "  --draft-vocab full|reduced|guarded loads DFlash 2. Reduced scores 24K plus conversation tokens. Guarded switches back to full when coverage drops (default full)."
            );
            println!(
                "  --draft-head separate|paired|gpu selects DFlash scoring. GPU uses device candidate selection when available. Pairing requires concurrent chats."
            );
            println!(
                "  --short-windows enables experimental short projections, single-token and verification DeltaNet kernels, batched expert ranking, compact scheduling and advance command recording for fully GPU-routed decode (default off)."
            );
            println!(
                "  --verify-window full|adaptive loads DFlash 2. Adaptive shortens low-confidence proposal blocks before target verification (default full)."
            );
            println!(
                "  --expert-kernel standard|matrix enables experimental cooperative matrices for grouped prompt experts (default standard)"
            );
            println!(
                "  --kv-cache f32|f16|int8|int4 sets target KV storage (default f32, integer modes use f16 for DFlash)"
            );
            println!(
                "  --kv-host-mib N budgets host-visible space for overflow KV pages (default 0)."
            );
            println!(
                "  --context auto|N sizes the prompt + output budget per chat (default 8192). Auto uses model metadata and available GPU memory."
            );
            return Ok(());
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--dir" => dir = value.into(),
            "--prompt" => prompt = Some(value),
            "--messages-file" => messages_file = Some(PathBuf::from(value)),
            "--prefill-batch" => batch = Some(value.parse()?),
            "--prefill-kernel" => kernel = value.parse()?,
            "--expert-kernel" => expert_kernel = value.parse()?,
            "--prefill-routing" => routing = value.parse()?,
            "--gpu-route-layers" => gpu_layers = value.parse()?,
            "--cpu-expert-layers" => cpu_layers = value.parse()?,
            "--cache-policy" => policy = value.parse()?,
            "--cache-layout" => layout = value.parse()?,
            "--kv-cache" => kv_cache = value.parse()?,
            "--kv-host-mib" => kv_host_mib = value.parse()?,
            "--context" => context = value.parse()?,
            "--slots" => slots = value.parse()?,
            "--expert-host-mib" => expert_host_mib = Some(value.parse()?),
            "--vram-reserve-mib" => reserve_mib = Some(value.parse()?),
            "--tokens" => tokens = value.parse()?,
            "--draft" => draft = Some(value.parse::<DraftMode>()?),
            "--draft-vocab" => draft_vocab = Some(value.parse::<DraftVocab>()?),
            "--draft-head" => draft_head = Some(value.parse::<DraftHead>()?),
            "--verify-window" => verify_window = Some(value.parse::<VerifyWindow>()?),
            "--output" => output = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown native option {flag}").into()),
        }
    }
    let include_ids = messages_file.is_some();
    let input = match (messages_file, prompt) {
        (Some(_), Some(_)) => return Err("choose --prompt or --messages-file".into()),
        (Some(path), None) => read_messages(&std::fs::read(path)?)?,
        (None, text) => vec![Message {
            role: "user".into(),
            content: text.unwrap_or_else(|| "What is 17 + 25? Answer with just the number.".into()),
        }],
    };
    let messages: Vec<_> = input
        .iter()
        .map(|m| (m.role.as_str(), m.content.as_str()))
        .collect();
    let start = Instant::now();
    let checkpoint = NativeCheckpoint::open(&dir)?;
    let model = checkpoint.model();
    if !model.is_moe() {
        if let Some(flag) = moe_flag {
            return Err(format!("{flag} is unavailable for dense {}", model.name()).into());
        }
        let mut engine = DenseEngine::load_for_request(checkpoint, context, &messages, tokens)?;
        let load_ms = start.elapsed().as_secs_f64() * 1000.;
        let report = engine.generate(&messages, tokens)?;
        let mut data = json!({"engine":"portable-moe/wgpu","adapter":Gpu::open().name(),
            "model":model.name(),"architecture":model.architecture(),"load_ms":load_ms,
            "memory":engine.memory(),"first_token_ms":report.last_token_ms.map(|_|report.prefill_ms),
            "last_token_ms":report.last_token_ms,"report":report});
        if include_ids {
            data["prompt_ids"] = json!(engine.prompt_ids(&messages)?);
        } else {
            data["prompt"] = json!(input[0].content);
        }
        return write_report(data, output, || None);
    }
    slots.validate(layout, reserve_mib)?;
    routing.validate(gpu_layers, slots.minimum())?;
    if overlap_transfers
        && (expert_kernel != ExpertKernel::Matrix
            || gpu_layers == 0
            || routing == PrefillRouting::Cpu)
    {
        return Err("--overlap-transfers requires matrix experts and GPU prompt routing".into());
    }
    if cpu_layers > portable_moe::qwen::LAYERS {
        return Err("expected --cpu-expert-layers 0..40".into());
    }
    let neural_options = draft_vocab.is_some() || verify_window.is_some() || draft_head.is_some();
    if neural_options && draft == Some(DraftMode::Fixed(0)) {
        return Err("use neural draft options with --draft auto or 1..7".into());
    }
    dflash |= neural_options;
    let draft = draft.unwrap_or(DraftMode::Fixed(if dflash { 7 } else { 0 }));
    dflash |= draft == DraftMode::Auto;
    if profile && host_profile {
        return Err("choose one profiling mode".into());
    }
    let loaded = checkpoint.load_moe(LoadOptions {
        context,
        kv_cache,
        kv_host_mib,
        slots,
        reserve_mib,
        expert_host_mib,
        cache_layout: layout,
        prefill_kernel: kernel,
        expert_kernel,
        short_windows,
        gpu_layers,
        dflash,
        draft_head: draft_head.unwrap_or_default(),
    })?;
    let slots = loaded.cache_plan.slots_per_layer;
    routing.validate(loaded.cache_plan.gpu_route_layers, slots)?;
    let mut engine = loaded.engine;
    engine.set_cpu_expert_layers(cpu_layers)?;
    if dflash {
        engine.set_draft_vocab(draft_vocab.unwrap_or_default())?;
        engine.set_verify_window(verify_window.unwrap_or_default())?;
    }
    engine.set_prefill_routing(routing);
    engine.set_transfer_overlap(overlap_transfers)?;
    engine.set_cache_policy(policy);
    let bank_ms = loaded.bank_ms;
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    if host_profile {
        engine.set_host_profiling();
    } else {
        engine.set_profiling(profile);
    }
    if let Some(n) = batch {
        engine.set_prefill_batch(n)?;
    }
    // Time visible tokens at the generation callback. Ignore prefill progress
    // and EOS-only callbacks. Multiple verified tokens can arrive together.
    let mut first_token_ms = None;
    let mut last_token_ms = None;
    let mut seen = 0;
    let request = Instant::now();
    let report = engine.generate(&messages, tokens, draft, |r, _| {
        if r.tokens.len() > seen {
            let elapsed = request.elapsed().as_secs_f64() * 1000.;
            first_token_ms.get_or_insert(elapsed);
            last_token_ms = Some(elapsed);
            seen = r.tokens.len();
        }
        true
    })?;
    let mut data = json!({"engine":"portable-moe/wgpu","adapter":Gpu::open().name(),
        "draft_head":engine.draft_head(),
        "model":format!("{} Q2_K",engine.model().name()),"architecture":engine.model().architecture(),"gpu_route_layers":loaded.cache_plan.gpu_route_layers,"cache_runtime":engine.cache_runtime(),"bank_ms":bank_ms,"slots_per_layer":slots,"draft":draft,
        "context_plan":engine.context_plan(),"cache_layout":layout,"cache_plan":loaded.cache_plan,"layer_capacities":engine.layer_stats().iter().map(|l| l.capacity).collect::<Vec<_>>(),
        "prefill_batch":engine.prefill_batch(),"prefill_routing":routing,"overlap_transfers":overlap_transfers,"load_ms":load_ms,"first_token_ms":first_token_ms,
        "last_token_ms":last_token_ms,"report":report});
    if include_ids {
        data["prompt_ids"] = json!(engine.prompt_ids(&messages)?);
    } else {
        data["prompt"] = json!(input[0].content);
    }
    write_report(data, output, || Some(json!(engine.layer_stats())))
}

fn write_report(
    mut data: serde_json::Value,
    output: Option<PathBuf>,
    layers: impl FnOnce() -> Option<serde_json::Value>,
) -> CliResult<()> {
    println!("{}", serde_json::to_string_pretty(&data)?);
    if let Some(path) = output {
        if let Some(layers) = layers() {
            data["layers"] = layers;
        }
        let file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(path)?;
        serde_json::to_writer(file, &data)?;
    }
    Ok(())
}

#[test]
fn benchmark_messages_preserve_history_and_reject_invalid_roles() {
    let input = br#"[{"role":"assistant","content":"prior"},{"role":"user","content":"again"}]"#;
    let messages = read_messages(input).unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[1].content, "again");
    assert!(read_messages(b"[]").is_err());
    assert!(read_messages(br#"[{"role":"tool","content":"x"}]"#).is_err());
}
