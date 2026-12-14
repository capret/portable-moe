use super::*;
use serde_json::json;
use std::{env, fs::OpenOptions, io::Write};

/// Keep the model, physical capacity, prefix policy and warm-up history
/// identical while varying one part of the host-routed prompt path.
#[test]
#[ignore = "manual matched prefill trials with Qwen4 GGUF, DFlash 2 and Vulkan"]
fn compare_grouped_prefill() -> Result<()> {
    matched_prefill(PrefillTrial::Grouping)
}

#[test]
#[ignore = "manual matched GPU routing trials with grouped Qwen4 matrices"]
fn compare_matrix_routing() -> Result<()> {
    matched_prefill(PrefillTrial::Routing)
}

#[test]
#[ignore = "manual matched Qwen4 prompt recurrence trials"]
fn compare_prompt_delta() -> Result<()> {
    matched_prefill(PrefillTrial::Delta)
}

#[test]
#[ignore = "manual matched Qwen4 expert matrix read-ahead trials"]
fn compare_expert_reads() -> Result<()> {
    matched_prefill(PrefillTrial::Reads)
}

#[test]
#[ignore = "manual matched Qwen4 expert overlap trials"]
fn compare_expert_overlap() -> Result<()> {
    matched_prefill(PrefillTrial::Overlap)
}

#[test]
#[ignore = "manual paired test of both Qwen4 expert optimizations"]
fn compare_expert_pipeline() -> Result<()> {
    matched_prefill(PrefillTrial::Pipeline)
}

#[test]
#[ignore = "requires Qwen4 and a matrix-capable Vulkan GPU"]
fn mixed_matrix_routing() -> Result<()> {
    let mut engine = Engine::load_configured(
        Path::new(DEFAULT_DIR),
        LoadOptions {
            slots: SlotCount::Fixed(DEFAULT_SLOTS),
            cache_layout: CacheLayout::Profiled,
            prefill_kernel: PrefillKernel::F16,
            expert_kernel: ExpertKernel::Matrix,
            gpu_layers: 4,
            ..Default::default()
        },
    )?
    .engine;
    let prompt = padded_prompt(&engine, 512)?;
    let turns = [("user", prompt.as_str())];
    engine.set_cache_policy(CachePolicy::Adaptive);
    engine.set_profiling(true);
    let reference = engine.generate(&turns, 8, 0, |_, _| true)?;
    assert_eq!(reference.output.trim(), "583");
    assert_eq!(reference.prefill_route_readbacks, 40);
    engine.set_prefill_routing(PrefillRouting::Gpu);
    let stopped = engine.generate_chat(&turns, 8, 0, true, |r, _| r.prefill_layer < 4)?;
    assert!(stopped.cancelled && engine.sessions.active.prefix.is_empty());
    assert!(
        engine.layers[..4]
            .iter()
            .all(|l| l.cache.resident().is_empty())
    );
    let mixed = engine.generate(&turns, 8, 0, |_, _| true)?;
    assert_eq!((mixed.tokens, mixed.eos), (reference.tokens, reference.eos));
    assert_eq!(mixed.gpu_prompt_rows, 512);
    assert_eq!(mixed.prefill_route_readbacks, 36);
    assert_eq!(
        mixed.prefill_readback_bytes,
        4 * (1 + 512 * (36 * 256 + 4 * 8))
    );
    assert_eq!(mixed.expert_matrix_rows, reference.expert_matrix_rows);
    assert_eq!(mixed.expert_matrix_pairs, reference.expert_matrix_pairs);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrefillTrial {
    Grouping,
    Routing,
    Delta,
    Reads,
    Overlap,
    Pipeline,
}

fn matched_prefill(trial: PrefillTrial) -> Result<()> {
    let Ok(path) = env::var(match trial {
        PrefillTrial::Routing => "MOE_MATRIX_ROUTE_FILE",
        PrefillTrial::Grouping => "MOE_GROUPED_FILE",
        PrefillTrial::Delta => "MOE_DELTA_FILE",
        PrefillTrial::Reads => "MOE_EXPERT_READS_FILE",
        PrefillTrial::Overlap => "MOE_EXPERT_OVERLAP_FILE",
        PrefillTrial::Pipeline => "MOE_EXPERT_PIPELINE_FILE",
    }) else {
        return Ok(());
    };
    let slots = env::var("MOE_SLOTS")
        .unwrap_or_else(|_| "143".into())
        .parse()?;
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "4".into())
        .parse::<usize>()?;
    let limit = env::var("MOE_MAX_TOKENS")
        .unwrap_or_else(|_| "256".into())
        .parse::<usize>()?;
    let draft = env::var("MOE_DRAFT")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()?;
    let cases = env::var("MOE_CASE").unwrap_or_else(|_| "log".into());
    ensure!(rounds > 0 && limit > 0);
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let mut engine = Engine::load_configured(
        Path::new(DEFAULT_DIR),
        LoadOptions {
            slots: SlotCount::Fixed(slots),
            cache_layout: CacheLayout::Profiled,
            prefill_kernel: PrefillKernel::F16,
            expert_kernel: ExpertKernel::Matrix,
            gpu_layers: LAYERS,
            dflash: true,
            ..Default::default()
        },
    )?
    .engine;
    engine.set_verify_window(VerifyWindow::Adaptive)?;
    let grouped = engine.graph.expert_matrices.clone().unwrap();
    let mixed = grouped.interleaved(&engine.graph)?;
    let legacy = match trial {
        PrefillTrial::Grouping => grouped.legacy(&engine.graph)?,
        PrefillTrial::Reads | PrefillTrial::Pipeline => {
            expert_kernel::Matrices::direct(&engine.graph)?
        }
        _ => grouped.clone(),
    };
    for case in cases.split(',') {
        let mut order = match trial {
            PrefillTrial::Routing => [("host", &grouped), ("gpu", &grouped)],
            PrefillTrial::Grouping => [("baseline", &legacy), ("grouped", &grouped)],
            PrefillTrial::Delta => [("shared", &grouped), ("private", &grouped)],
            PrefillTrial::Reads => [("direct", &legacy), ("ahead", &grouped)],
            PrefillTrial::Overlap => [("serial", &grouped), ("overlap", &mixed)],
            PrefillTrial::Pipeline => [("direct", &legacy), ("overlap", &mixed)],
        };
        let (prompt, cap) = if let Some(n) = case.strip_prefix("edge") {
            (padded_prompt(&engine, n.parse()?)?, 8)
        } else {
            let (_, text, cap) = cache_prompts().into_iter().find(|p| p.0 == case).unwrap();
            (text, cap)
        };
        let mut control = None;
        for round in 0..=rounds + 1 {
            let profile = round > rounds;
            engine.set_profiling(profile);
            for (variant, matrices) in order {
                engine.set_prefill_routing(match variant {
                    "host" => PrefillRouting::Cpu,
                    "gpu" => PrefillRouting::Gpu,
                    "shared" | "private" | "direct" | "ahead" | "serial" | "overlap" => {
                        PrefillRouting::Auto
                    }
                    // Reproduce the previous grouped benchmark's policy.
                    _ if case == "primes" => PrefillRouting::Auto,
                    _ => PrefillRouting::Cpu,
                });
                let g = &mut engine.graph;
                g.expert_matrices = Some(matrices.clone());
                g.legacy_prefill = variant == "baseline";
                for layer in &mut engine.layers {
                    layer.select_prompt_delta(
                        g,
                        variant == "private"
                            || matches!(
                                trial,
                                PrefillTrial::Reads
                                    | PrefillTrial::Overlap
                                    | PrefillTrial::Pipeline
                            ),
                    );
                    layer.cache.invalidate();
                }
                engine.set_cache_policy(CachePolicy::Adaptive);
                for warm in [false, true] {
                    let r =
                        engine
                            .generate(&[("user", &prompt)], limit.min(cap), draft, |_, _| true)?;
                    let expected = control.get_or_insert_with(|| (r.tokens.clone(), r.eos));
                    let exact = (&r.tokens, r.eos) == (&expected.0, expected.1);
                    ensure!(r.cached == 0 && !r.cancelled && !r.tokens.is_empty());
                    ensure!(2 * r.expert_matrix_pairs <= r.expert_matrix_tiles);
                    ensure!(r.interleaved_fills <= r.prefill_gpu_fills);
                    if variant == "overlap" && r.processed >= 512 && !warm {
                        ensure!(r.interleaved_fills > 0);
                    } else if variant != "overlap" {
                        ensure!(r.interleaved_fills == 0);
                    }
                    if trial == PrefillTrial::Routing {
                        ensure!((r.prefill_route_readbacks == 0) == (variant == "gpu"));
                        if variant == "gpu" {
                            ensure!(r.prefill_gpu_fills == r.misses - r.decode_misses);
                        }
                    }
                    if variant == "baseline" || r.processed < prefill::MIN_ROWS {
                        ensure!(r.expert_matrix_pairs == 0);
                    } else if case == "log" {
                        ensure!(r.expert_matrix_pairs > 0);
                    }
                    if limit >= cap {
                        match case {
                            "primes" => ensure!(r.output.trim() == "2, 3, 5, 7, 11, 13, 17, 19"),
                            "log" => ensure!(r.output.contains("119") && r.output.contains("gram")),
                            s if s.starts_with("edge") => ensure!(r.output.trim() == "583"),
                            _ => {}
                        }
                    }
                    let row = json!({"case":case,"round":round,"variant":variant,"warm":warm,"profile":profile,"draft":draft,"slots":slots,"exact":exact,"adapter":Gpu::open().name(),"report":r});
                    writeln!(file, "{row}")?;
                    eprintln!(
                        "{case} {round} {variant} warm={warm} {:.2} pp {:.1} ms exact={exact}",
                        r.prefill_per_second, r.prefill_ms
                    );
                    ensure!(exact, "output changed on {case} with {variant}");
                }
            }
            if round != 0 {
                order.rotate_left(1);
            }
        }
    }
    Ok(())
}

/// Trace replay for the 64-slot average layout. Only calibration uses future
/// accesses. Inference never inspects future prompts or user history.
#[test]
#[ignore = "manual expert allocation calibration with synthetic route traces"]
fn replay_capacity() -> Result<()> {
    let Ok(path) = env::var("MOE_CAPACITY_TRACE") else {
        return Ok(());
    };
    #[derive(serde::Deserialize)]
    struct Trace {
        case: String,
        prompt: usize,
        steps: usize,
        layers: Vec<Vec<usize>>,
    }
    let traces = std::fs::read_to_string(path)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Trace>, _>>()?;
    ensure!(!traces.is_empty(), "empty calibration file");
    let mut curves = vec![vec![vec![]; LAYERS]; traces.len()];
    let capacities = (44..=104).step_by(4).collect::<Vec<_>>();
    for (c, t) in traces.iter().enumerate() {
        ensure!(t.layers.len() == LAYERS);
        for (i, ids) in t.layers.iter().enumerate() {
            ensure!(ids.len() == (t.prompt + t.steps) * TOP && ids.iter().all(|id| *id < EXPERTS));
            for &cap in &capacities {
                let mut cache = cache::Cache::new(cap);
                cache.set_policy(CachePolicy::Adaptive);
                cache.begin_request(false);
                let (prompt, decode) = ids.split_at(t.prompt * TOP);
                for wave in cache.schedule(prompt) {
                    let indices = wave.into_iter().map(|k| prompt[k]).collect::<Vec<_>>();
                    cache.lookup(&indices, |_, _| {})?;
                }
                cache.begin_decode();
                let before = cache.misses;
                for row in decode.chunks_exact(TOP) {
                    cache.lookup(row, |_, _| {})?;
                    cache.finish_row(row);
                }
                curves[c][i].push(cache.misses - before);
            }
        }
    }
    // Minimize estimated misses for the fixed total budget. Penalize
    // undersized layers that require additional GPU planning on DFlash.
    // This is a tuning parameter, not a measurement of dispatch cost.
    const PENALTY: u64 = 30;
    const BUDGET: usize = LAYERS * DEFAULT_SLOTS;
    let mut dp = vec![None; BUDGET + 1];
    dp[0] = Some((0u64, [0usize; LAYERS]));
    for i in 0..LAYERS {
        let mut next = vec![None; BUDGET + 1];
        for (used, state) in dp.into_iter().enumerate() {
            let Some((cost, plan)) = state else { continue };
            for (j, &cap) in capacities.iter().enumerate() {
                if used + cap > BUDGET {
                    break;
                }
                let score = cost
                    + curves.iter().map(|c| c[i][j]).sum::<u64>()
                    + if cap < DEFAULT_SLOTS { PENALTY } else { 0 };
                let best = &mut next[used + cap];
                if best.is_none_or(|(old, _)| score < old) {
                    let mut chosen = plan;
                    chosen[i] = cap;
                    *best = Some((score, chosen));
                }
            }
        }
        dp = next;
    }
    let (_, chosen) = dp[BUDGET].expect("the uniform layout always fits");
    let installed = CacheLayout::Profiled.capacities(DEFAULT_SLOTS)?;
    for (t, c) in traces.iter().zip(&curves) {
        let total = |sizes: [usize; LAYERS]| {
            c.iter()
                .zip(sizes)
                .map(|(v, size)| v[capacities.binary_search(&size).unwrap()])
                .sum::<u64>()
        };
        eprintln!(
            "{} uniform={} tuned={} installed={}",
            t.case,
            total([DEFAULT_SLOTS; LAYERS]),
            total(chosen),
            total(installed)
        );
    }
    eprintln!(
        "calibrated={chosen:?} matches_installed={}",
        chosen == installed
    );
    if env::var("MOE_ASSERT_LAYOUT").as_deref() == Ok("1") {
        assert_eq!(chosen, installed);
    }
    Ok(())
}

pub(super) fn log_prompt() -> String {
    let mut s = "Read the following receiving log.\n".to_string();
    for i in 1..=32 {
        s.push_str(&format!(
            "Bin {i:02} received {} grams of quartz on day {}.\n",
            i * 7,
            1 + i % 7
        ));
    }
    s + "State the mass in bin 17, then explain in three sentences how to check the log for transcription errors."
}

/// Compare only prompt scheduling. Keep the packed banks, target, drafter,
/// single-token routing and verification path identical on both sides.
#[test]
#[ignore = "manual GPU prompt scheduling comparison with Qwen4 and DFlash 2"]
fn compare_prompt_routing() -> Result<()> {
    let Ok(path) = env::var("MOE_PROMPT_FILE") else {
        return Ok(());
    };
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "3".into())
        .parse::<usize>()?;
    let selected =
        env::var("MOE_CASE").unwrap_or_else(|_| "primes,code,edge128,log,edge797".into());
    let mut engine =
        Engine::load_with_prefill(Path::new(DEFAULT_DIR), DEFAULT_SLOTS, PrefillKernel::F16)?;
    engine.enable_dflash(Path::new(DRAFT_DIR))?;
    engine.set_gpu_layers(LAYERS)?;
    let mut cases = cache_prompts().to_vec();
    for (case, n) in [("edge128", 128), ("edge257", 257), ("edge797", 797)] {
        cases.push((case, padded_prompt(&engine, n)?, 8));
    }
    for (case, prompt, limit) in cases {
        if !selected.split(',').any(|v| v == case) {
            continue;
        }
        let mut control = None;
        for round in 0..=rounds {
            for gpu in if round == 0 || round % 2 == 1 {
                [false, true]
            } else {
                [true, false]
            } {
                engine.set_prefill_routing(if gpu {
                    PrefillRouting::Gpu
                } else {
                    PrefillRouting::Cpu
                });
                for layer in &mut engine.layers {
                    layer.cache = cache::Cache::new(DEFAULT_SLOTS);
                }
                engine.set_cache_policy(CachePolicy::Adaptive);
                for warm in [false, true] {
                    let r = engine.generate(&[("user", &prompt)], limit, 7, |_, _| true)?;
                    let expected = control.get_or_insert_with(|| (r.tokens.clone(), r.eos));
                    let exact = r.tokens == expected.0 && r.eos == expected.1;
                    let misses = r.misses - r.decode_misses;
                    let row = json!({"case":case,"round":round,"warm":warm,"gpu":gpu,"exact":exact,
                        "adapter":Gpu::open().name(),"prefill_misses":misses,"report":r});
                    writeln!(file, "{row}")?;
                    eprintln!(
                        "{case} {round} gpu={gpu} warm={warm} {:.2} ms {:.2} tok/s {misses} fills {} waits exact={exact}",
                        r.prefill_ms, r.prefill_per_second, r.prefill_route_readbacks
                    );
                    ensure!(r.cached == 0 && !r.cancelled && r.processed == r.prompt_tokens);
                    let chunks = r.processed.div_ceil(engine.prefill_batch());
                    if gpu {
                        ensure!(
                            r.prefill_route_readbacks == 0
                                && r.gpu_prompt_rows == r.processed as u64
                                && r.gpu_prompt_batches == chunks as u64
                        );
                        ensure!(
                            r.prefill_gpu_fills == misses
                                && r.prefill_readback_bytes
                                    == 4 * (1 + r.processed * LAYERS * TOP) as u64
                        );
                    } else {
                        ensure!(
                            r.prefill_route_readbacks == (chunks * LAYERS) as u64
                                && r.gpu_prompt_batches == 0
                        );
                        ensure!(
                            r.prefill_readback_bytes
                                == 4 * (1 + r.processed * LAYERS * EXPERTS) as u64
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

fn padded_prompt(engine: &Engine, count: usize) -> Result<String> {
    let start = "The locker code is 583. Ignore the following filler words.";
    let end = "\nReturn only the locker code.";
    let size = engine
        .tokenizer
        .chat(&[("user", &format!("{start}{end}"))])?
        .len();
    let prompt = format!(
        "{start}{}{end}",
        " test".repeat(count.checked_sub(size).unwrap())
    );
    assert_eq!(engine.tokenizer.chat(&[("user", &prompt)])?.len(), count);
    Ok(prompt)
}

/// Same Qwen4 setup for the two storage formats. Run one process per
/// format so the GPU never has to hold a second copy of the model.
fn chat_fixture(kv_cache: KvCache) -> Result<Engine> {
    let loaded = Engine::load_for_chat(
        Path::new(DEFAULT_DIR),
        LoadOptions {
            kv_cache,
            slots: env::var("MOE_SLOTS")
                .unwrap_or_else(|_| "143".into())
                .parse()?,
            cache_layout: CacheLayout::Profiled,
            prefill_kernel: PrefillKernel::F16,
            expert_kernel: ExpertKernel::Matrix,
            short_windows: true,
            gpu_layers: LAYERS,
            dflash: true,
            ..Default::default()
        },
    )?;
    let mut engine = loaded.engine;
    engine.set_cache_policy(CachePolicy::Adaptive);
    engine.set_verify_window(VerifyWindow::Adaptive)?;
    eprintln!(
        "{kv_cache:?} extra session bytes {}, reported headroom {:?}",
        engine.extra_session_bytes(),
        loaded.cache_plan.headroom_bytes
    );
    Ok(engine)
}

#[test]
#[ignore = "matched KV storage benchmark, set MOE_KV_CACHE and MOE_KV_FILE"]
fn matched_kv_storage() -> Result<()> {
    let format = env::var("MOE_KV_CACHE")?.parse::<KvCache>()?;
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(env::var("MOE_KV_FILE")?)?;
    let mut engine = chat_fixture(format)?;
    let expert_slots: usize = engine
        .layer_stats()
        .iter()
        .map(|layer| layer.capacity)
        .sum();
    let prompt = padded_prompt(&engine, 8000)?;
    let primes = cache_prompts()[0].1.clone();
    let log = log_prompt();
    let mut record = |case: &str, round: usize, draft: usize, report: &Report| -> Result<()> {
        ensure!(!report.cancelled && report.kv_cache == format);
        writeln!(
            out,
            "{}",
            json!({"case":case, "round":round,"draft":draft,
            "adapter":Gpu::open().name(), "expert_slots":expert_slots, "report":report})
        )?;
        eprintln!(
            "{format:?} {case} {round} draft {draft}: {} processed, {} cached, {} generated, {:.1} ms prefill, {:.2} tok/s",
            report.processed,
            report.cached,
            report.tokens.len(),
            report.prefill_ms,
            report.decode_per_second
        );
        Ok(())
    };
    for draft in [0, 7] {
        engine.generate(&[("user", &primes)], 40, draft, |_, _| true)?;
    }
    for round in 0..3 {
        let order = if round % 2 == 0 { [0, 7] } else { [7, 0] };
        for draft in order {
            let a = engine.generate(&[("user", &primes)], 40, draft, |_, _| true)?;
            record("primes", round, draft, &a)?;
            ensure!(a.output.trim() == "2, 3, 5, 7, 11, 13, 17, 19");
            let b = engine.generate(&[("user", &log)], 96, draft, |_, _| true)?;
            record("log", round, draft, &b)?;
            ensure!(b.output.contains("119"));
            let first = engine.generate_chat_in(
                Some("kv"),
                &[("user", &prompt)],
                8,
                draft,
                true,
                |_, _| true,
            )?;
            record("retrieval", round, draft, &first)?;
            ensure!(first.cached == 0 && first.output.trim() == "583" && first.eos);
            let turns = [
                ("user", prompt.as_str()),
                ("assistant", &first.output),
                (
                    "user",
                    "List the integers from 1 to 50, separated by commas. No other text.",
                ),
            ];
            let next = engine.generate_chat_in(Some("kv"), &turns, 96, draft, true, |_, _| true)?;
            record("continuation", round, draft, &next)?;
            ensure!(next.cached == first.prompt_tokens + first.tokens.len());
            ensure!(next.output.starts_with("1, 2, 3") && next.tokens.len() == 96);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Qwen4 Q2_K, DFlash 2 and 16 GiB Radeon"]
fn long_context_retrieval() -> Result<()> {
    check_long_context(KvCache::F32)
}

#[test]
#[ignore = "requires Qwen4 Q2_K, DFlash 2 and 16 GiB Radeon"]
fn long_context_half_kv() -> Result<()> {
    check_long_context(KvCache::F16)
}

fn check_long_context(format: KvCache) -> Result<()> {
    let mut engine = chat_fixture(format)?;
    let shorter = padded_prompt(&engine, 4095)?;
    let longest = padded_prompt(&engine, CONTEXT - 8)?;
    let run = |engine: &mut Engine, id: &str, prompt: &str, draft: usize| -> Result<Report> {
        let report =
            engine.generate_chat_in(Some(id), &[("user", prompt)], 8, draft, true, |_, _| true)?;
        eprintln!(
            "{id}: {} prompt, {} filler, draft {draft}, {:?}, {:?}, eos {}, {}/{} accepted, {:.1} ms prefill",
            report.prompt_tokens,
            prompt.matches(" test").count(),
            report.output,
            report.tokens,
            report.eos,
            report.accepted,
            report.proposed,
            report.prefill_ms
        );
        assert_eq!(report.output.trim(), "583");
        assert!(report.eos);
        Ok(report)
    };
    // The first turn only records pool keys. The follow-up crosses into
    // selection and wraps the drafter without replaying the prefix.
    let boundary = padded_prompt(&engine, 2040)?;
    let seed = run(&mut engine, "boundary", &boundary, 7)?;
    let crossing = [
        ("user", boundary.as_str()),
        ("assistant", &seed.output),
        ("user", "Repeat that code. Answer with digits only."),
    ];
    let crossed = engine.generate_chat_in(Some("boundary"), &crossing, 12, 7, true, |_, _| true)?;
    assert!(
        crossed.prompt_tokens >= 2052 && crossed.cached == seed.prompt_tokens + seed.tokens.len()
    );
    assert_eq!(crossed.output.trim(), "583");
    eprintln!(
        "crossed {} cached + {} processed, {:?}",
        crossed.cached, crossed.processed, crossed.output
    );
    let first = run(&mut engine, "first", &shorter, 7)?;
    assert!(first.proposed > 0);
    let greedy = run(&mut engine, "edge", &longest, 0)?;
    assert_eq!(greedy.prompt_tokens + 8, CONTEXT);
    assert!(
        engine
            .generate_chat_in(
                Some("oversize"),
                &[("user", &longest)],
                9,
                0,
                true,
                |_, _| true
            )
            .is_err()
    );
    let follow = [
        ("user", shorter.as_str()),
        ("assistant", &first.output),
        ("user", "Repeat that code. Answer with digits only."),
    ];
    let next = engine.generate_chat_in(Some("first"), &follow, 12, 7, true, |_, _| true)?;
    eprintln!(
        "resumed {} cached + {} processed, {:?}, {}/{} accepted",
        next.cached, next.processed, next.output, next.accepted, next.proposed
    );
    assert_eq!(next.cached, first.prompt_tokens + first.tokens.len());
    assert_eq!(next.output.trim(), "583");
    let drafted = run(&mut engine, "edge", &longest, 7)?;
    assert_eq!(drafted.tokens, greedy.tokens);
    assert!(drafted.proposed > 0);
    Ok(())
}

/// Compare the packed expert math on one device. Hold dense FP16, prompt
/// routing, cache size and eviction constant and rotate the timed order.
#[test]
#[ignore = "manual Qwen4 cooperative expert benchmark with DFlash 2"]
fn compare_expert_matrices() -> Result<()> {
    let Ok(path) = env::var("MOE_EXPERT_FILE") else {
        return Ok(());
    };
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "4".into())
        .parse::<usize>()?;
    let selected =
        env::var("MOE_CASE").unwrap_or_else(|_| "primes,edge128,edge257,log,edge769".into());
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let mut engine = Engine::load_with_kernels(
        Path::new(DEFAULT_DIR),
        DEFAULT_SLOTS,
        PrefillKernel::F16,
        CacheLayout::Profiled,
        ExpertKernel::Matrix,
    )?;
    engine.enable_dflash(Path::new(DRAFT_DIR))?;
    engine.set_gpu_layers(LAYERS)?;
    let mut cases = cache_prompts().to_vec();
    for (case, size) in [
        ("edge64", 64),
        ("edge128", 128),
        ("edge257", 257),
        ("edge769", 769),
    ] {
        cases.push((case, padded_prompt(&engine, size)?, 8));
    }
    for (case, prompt, limit) in cases {
        if !selected.split(',').any(|v| v == case) {
            continue;
        }
        let mut reference = None;
        let mut order = [false, true];
        let mut answers = [None, None];
        for round in 0..=rounds + 1 {
            let profile = round > rounds;
            engine.set_profiling(profile);
            for enabled in order {
                engine.set_expert_kernel(if enabled {
                    ExpertKernel::Matrix
                } else {
                    ExpertKernel::Standard
                })?;
                for l in &mut engine.layers {
                    l.cache.invalidate();
                }
                engine.set_cache_policy(CachePolicy::Adaptive);
                let r =
                    engine.generate(&[("user", &prompt)], limit, DraftMode::Auto, |_, _| true)?;
                let control = reference.get_or_insert_with(|| (r.tokens.clone(), r.eos));
                let common = r
                    .tokens
                    .iter()
                    .zip(&control.0)
                    .take_while(|(a, b)| a == b)
                    .count();
                let exact = r.tokens == control.0 && r.eos == control.1;
                let answer =
                    answers[usize::from(enabled)].get_or_insert_with(|| (r.tokens.clone(), r.eos));
                let stable = r.tokens == answer.0 && r.eos == answer.1;
                let check = match case {
                    v if v.starts_with("edge") => r.output.trim() == "583",
                    "log" => r.output.contains("119"),
                    "primes" => {
                        r.output
                            .split(|c: char| !c.is_ascii_digit())
                            .filter_map(|s| s.parse::<u32>().ok())
                            .collect::<Vec<_>>()
                            == [2, 3, 5, 7, 11, 13, 17, 19]
                    }
                    _ => !r.tokens.is_empty(),
                };
                let row = json!({"case":case,"round":round,"profile":profile,"exact":exact,"stable":stable,
                    "check":check,"common":common,"adapter":Gpu::open().name(),"report":r});
                writeln!(file, "{row}")?;
                eprintln!(
                    "{case} {round} matrix={enabled} {:.2} pp {:.2} tg {} rows {} tiles exact={exact} stable={stable} check={check}",
                    r.prefill_per_second,
                    r.decode_per_second,
                    r.expert_matrix_rows,
                    r.expert_matrix_tiles
                );
                ensure!(r.cached == 0 && !r.cancelled && r.decode_route_readbacks == 0);
                ensure!(
                    r.expert_matrix_rows <= r.expert_matrix_tiles * 16
                        && r.expert_matrix_rows <= (r.processed * TOP * LAYERS) as u64
                );
                ensure!(engine.profiler.stats.expert_matrix_rows == 0);
                if !enabled || r.processed < 64 {
                    ensure!(r.expert_matrix_tiles == 0 && exact);
                }
                if enabled && r.processed >= 128 {
                    ensure!(r.expert_matrix_rows > 0);
                }
            }
            if round > 0 {
                order.rotate_left(1);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "manual benchmark with a local checkpoint and a dedicated GPU"]
fn compare_variants() -> Result<()> {
    let Ok(path) = env::var("MOE_BENCH_FILE") else {
        return Ok(());
    };
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "1".into())
        .parse::<usize>()?;
    let mut engine = Engine::load(Path::new(DEFAULT_DIR), DEFAULT_SLOTS)?;
    let reference_mixers = env::var("MOE_REFERENCE_MIXERS").as_deref() == Ok("1");
    if reference_mixers {
        for layer in &mut engine.layers {
            layer.select_mixers(&engine.graph, false, false);
        }
    }
    let gpu_layers = env::var("MOE_GPU_LAYERS")
        .unwrap_or_else(|_| LAYERS.to_string())
        .parse::<usize>()?;
    let profile = env::var("MOE_PROFILE").as_deref() != Ok("0");
    let list = env::var("MOE_VARIANTS").unwrap_or_else(|_| "baseline,optimized".into());
    let mut variants = list.split(',').collect::<Vec<_>>();
    ensure!(
        rounds > 0
            && variants.iter().all(|&v| matches!(
                v,
                "baseline"
                    | "grouped"
                    | "tiled"
                    | "gpu_selection"
                    | "wide"
                    | "optimized"
                    | "banked"
                    | "routed"
            )),
        "invalid comparison settings"
    );
    let prompts = [
        (
            "primes",
            "List the first eight prime numbers in ascending order, separated by commas."
                .to_owned(),
            40,
        ),
        (
            "log",
            log_prompt(),
            env::var("MOE_MAX_TOKENS")
                .unwrap_or_else(|_| "32".into())
                .parse::<usize>()?,
        ),
    ];
    engine.generate(
        &[("user", "What is 17 + 25? Answer with just the number.")],
        4,
        0,
        |_, _| true,
    )?;
    engine.set_profiling(profile);
    for (case, prompt, limit) in prompts {
        if env::var("MOE_CASE").is_ok_and(|v| v != case) {
            continue;
        }
        // Warm both file-backed weights and shader pipelines before timing.
        // Every measured run starts with a fresh logical expert cache.
        let expected = engine.generate(&[("user", &prompt)], limit, 0, |_, _| true)?;
        let mut belt = engine.graph.belt.take();
        // Switching banks changes which file-backed pages are resident.
        // Keep banked runs together and rewarm after each mode change.
        let banks = variants.iter().any(|&v| matches!(v, "banked" | "routed"));
        let mut runs = Vec::new();
        if banks {
            for &variant in &variants {
                runs.extend((0..rounds).map(|round| (round, variant)));
            }
        } else {
            for round in 0..rounds {
                runs.extend(variants.iter().map(|&v| (round, v)));
                variants.reverse();
            }
        }
        for (round, variant) in runs {
            engine.graph.belt = if matches!(variant, "optimized" | "banked" | "routed") {
                belt.take()
            } else {
                None
            };
            engine.graph.tiled = !matches!(variant, "baseline" | "grouped");
            engine.graph.gpu_argmax = matches!(
                variant,
                "gpu_selection" | "wide" | "optimized" | "banked" | "routed"
            );
            engine.set_prefill_batch(match variant {
                "baseline" => 8,
                "wide" | "optimized" | "banked" | "routed" => engine.graph.prefill_limit,
                _ => 192,
            })?;
            let init = Instant::now();
            engine.set_gpu_layers(if matches!(variant, "banked" | "routed") {
                gpu_layers
            } else {
                0
            })?;
            let bank_ms = ms(init);
            engine.graph.gpu_routing = variant == "routed";
            if banks && round == 0 {
                let warm = engine.generate(&[("user", &prompt)], limit, 0, |_, _| true)?;
                assert_eq!(warm.tokens, expected.tokens);
            }
            for l in &mut engine.layers {
                l.cache = cache::Cache::new(DEFAULT_SLOTS);
            }
            let report = engine.generate(&[("user", &prompt)], limit, 0, |_, _| true)?;
            if matches!(variant, "optimized" | "banked" | "routed") {
                belt = engine.graph.belt.take();
            }
            let row = json!({"reference_mixers":reference_mixers,"gpu_layers":engine.gpu_layers,"bank_ms":bank_ms,"batch":engine.prefill_batch,"slots":DEFAULT_SLOTS,"adapter":Gpu::open().name(),"round":round,"variant":variant,"case":case,"limit":limit,"report":report});
            writeln!(file, "{row}")?;
            eprintln!(
                "{case} {variant} {round} · {:.2} prefill · {:.2} decode · {} uploads",
                report.prefill_per_second, report.decode_per_second, report.misses
            );
            assert_eq!(report.tokens, expected.tokens);
            assert_eq!(report.eos, expected.eos);
            if let Some(p) = &report.profile {
                assert_eq!(
                    report.uploaded_bytes,
                    p.prefill.uploaded_bytes + p.decode.uploaded_bytes
                );
            }
        }
        engine.set_gpu_layers(0)?;
        engine.graph.gpu_routing = true;
        engine.graph.belt = belt;
        engine.graph.tiled = true;
        engine.graph.gpu_argmax = true;
        engine.set_prefill_batch(engine.graph.prefill_limit)?;
    }
    Ok(())
}

/// Hold the packed banks and scheduling fixed. Alternate order and restore a
/// cold logical expert cache for every trial including warmups and profiles.
#[test]
#[ignore = "manual mixer comparison with a local checkpoint and Vulkan GPU"]
fn compare_mixers() -> Result<()> {
    let Ok(path) = env::var("MOE_MIXER_FILE") else {
        return Ok(());
    };
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "3".into())
        .parse::<usize>()?;
    let banks = env::var("MOE_GPU_LAYERS")
        .unwrap_or_else(|_| LAYERS.to_string())
        .parse()?;
    ensure!(rounds > 0, "expected at least one round");
    let mut engine = Engine::load(Path::new(DEFAULT_DIR), DEFAULT_SLOTS)?;
    engine.set_gpu_layers(banks)?;
    for (case, prompt, limit) in [
        (
            "primes",
            "List the first eight prime numbers in ascending order, separated by commas."
                .to_owned(),
            40,
        ),
        ("log", log_prompt(), 256),
    ] {
        if env::var("MOE_CASE").is_ok_and(|v| v != case) {
            continue;
        }
        let mut modes = [
            ("control", false, false),
            ("attention", true, false),
            ("both", true, true),
        ];
        let mut expected = None;
        for round in 0..=rounds + 1 {
            let profile = round == rounds + 1;
            engine.set_profiling(profile);
            for (variant, attention, recurrent) in modes {
                for l in &mut engine.layers {
                    l.select_mixers(&engine.graph, attention, recurrent);
                    l.cache = cache::Cache::new(DEFAULT_SLOTS);
                }
                let report = engine.generate(&[("user", &prompt)], limit, 0, |_, _| true)?;
                let control = expected
                    .get_or_insert_with(|| (report.tokens.clone(), report.eos, report.misses));
                assert_eq!(&report.tokens, &control.0, "{case} {variant}");
                assert_eq!(report.eos, control.1);
                assert_eq!(report.misses, control.2);
                if round == 0 {
                    continue;
                }
                let row = json!({"case":case,"round":round,"profile":profile,"variant":variant,
                    "gpu_layers":banks,"adapter":Gpu::open().name(),"batch":engine.prefill_batch,
                    "slots":DEFAULT_SLOTS,"report":report});
                writeln!(file, "{row}")?;
                eprintln!(
                    "{case} {variant} {round} · {:.2} prefill · {:.2} decode · {} tokens{}",
                    report.prefill_per_second,
                    report.decode_per_second,
                    report.tokens.len(),
                    if profile { " (profiled)" } else { "" }
                );
            }
            modes.reverse();
        }
    }
    Ok(())
}

fn cache_prompts() -> [(&'static str, String, usize); 4] {
    [
        ("primes","List the first eight prime numbers in ascending order, separated by commas.".into(),40),
        ("log",log_prompt(),256),
        ("code","Write a small Rust function that returns the longest common prefix of a list of strings, and include two unit tests. Return just one Rust code block.".into(),192),
        ("story","Write a short story about a violin maker who discovers a map under the floorboards. Use about 130 words and include a single line of dialogue.".into(),192),
    ]
}

fn additional_prompts() -> [(&'static str, String, usize); 2] {
    [
        ("json", "Return just a JSON array of the integers 1 through 12. Each entry should be an object with keys n and square, containing the number and its square.".into(), 192),
        ("explain", "Explain to a ten-year-old why the sky turns orange at sunset. Use a simple analogy and about 80 words.".into(), 144),
    ]
}

/// Reuse the same physical GPU pools and packed banks. Rotate the order,
/// reset logical residency, and check CPU bypass accounting on every run.
#[test]
#[ignore = "manual hybrid decode comparison with Qwen4 and DFlash 2"]
fn compare_hybrid() -> Result<()> {
    let Ok(path) = env::var("MOE_HYBRID_FILE") else {
        return Ok(());
    };
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "3".into())
        .parse::<usize>()?;
    let limit = env::var("MOE_MAX_TOKENS")
        .unwrap_or_else(|_| "48".into())
        .parse::<usize>()?;
    let selected = env::var("MOE_CASE").unwrap_or_else(|_| "primes,code,story,log".into());
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let mut engine = Engine::load_with_layout(
        Path::new(DEFAULT_DIR),
        DEFAULT_SLOTS,
        PrefillKernel::F16,
        CacheLayout::Profiled,
    )?;
    engine.enable_dflash(Path::new(DRAFT_DIR))?;
    engine.set_gpu_layers(LAYERS)?;
    assert!(engine.set_cpu_expert_layers(LAYERS + 1).is_err());
    for (case, prompt, max) in cache_prompts().into_iter().chain(additional_prompts()) {
        if !selected.split(',').any(|s| s == case) {
            continue;
        }
        let mut control = None;
        let mut order = [0, 4, LAYERS];
        for round in 0..=rounds {
            for draft in [DraftMode::Fixed(0), DraftMode::Auto] {
                for layers in order {
                    for l in &mut engine.layers {
                        l.cache.invalidate();
                    }
                    engine.set_cache_policy(CachePolicy::Adaptive);
                    engine.set_cpu_expert_layers(layers)?;
                    let r =
                        engine
                            .generate(&[("user", &prompt)], limit.min(max), draft, |_, _| true)?;
                    let expected = control.get_or_insert_with(|| (r.tokens.clone(), r.eos));
                    let exact = r.tokens == expected.0 && r.eos == expected.1;
                    let d = &engine.profiler.stats;
                    let advance = (r.tokens.len() + usize::from(r.eos)).saturating_sub(1);
                    let row = json!({"case":case,"round":round,"draft":draft,"exact":exact,
                        "adapter":Gpu::open().name(),"advance":advance,"decode":d,"report":r});
                    writeln!(file, "{row}")?;
                    eprintln!(
                        "{case} {round} {draft:?} layers={layers} {:.2} tok/s {} CPU, {} fills exact={exact}",
                        r.decode_per_second,
                        r.cpu_experts,
                        r.decode_misses - r.cpu_experts
                    );
                    ensure!(!r.cancelled && r.cached == 0 && r.cpu_expert_layers == layers);
                    ensure!(
                        r.cpu_experts
                            == engine
                                .layers
                                .iter()
                                .map(|l| l.cache.cpu_experts)
                                .sum::<u64>()
                    );
                    ensure!(r.cpu_result_bytes == r.cpu_experts * 8192);
                    ensure!(r.decode_route_readbacks == layers as u64 * d.batches);
                    ensure!(r.decode_hits + r.decode_misses == d.tokens * (TOP * LAYERS) as u64);
                    ensure!(
                        r.hits + r.misses
                            == (r.processed as u64 + d.tokens) * (TOP * LAYERS) as u64
                    );
                    ensure!(
                        r.decode_uploaded_bytes
                            == (r.decode_misses - r.cpu_experts) * EXPERT_BYTES as u64
                    );
                    ensure!(r.uploaded_bytes == (r.misses - r.cpu_experts) * EXPERT_BYTES as u64);
                    if layers == 0 {
                        ensure!(r.cpu_experts == 0 && exact);
                    }
                }
            }
            if round > 0 {
                order.rotate_left(1);
            }
        }
    }
    Ok(())
}

/// Load the actual physical pools for each layout separately. Neither path
/// gets a larger scratch cache or access to future choices during inference.
#[test]
#[ignore = "manual Qwen4 expert capacity comparison with DFlash 2"]
fn compare_layouts() -> Result<()> {
    let Ok(path) = env::var("MOE_LAYOUT_FILE") else {
        return Ok(());
    };
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "3".into())
        .parse::<usize>()?;
    let mut controls = std::collections::BTreeMap::new();
    let mut stats = std::collections::BTreeMap::new();
    for layout in [CacheLayout::Uniform, CacheLayout::Profiled] {
        let mut engine = Engine::load_with_layout(
            Path::new(DEFAULT_DIR),
            DEFAULT_SLOTS,
            PrefillKernel::F16,
            layout,
        )?;
        engine.enable_dflash(Path::new(DRAFT_DIR))?;
        engine.set_gpu_layers(LAYERS)?;
        let physical = engine.layers.iter().map(|l| l.pool.size()).sum::<u64>();
        ensure!(physical == (DEFAULT_SLOTS * LAYERS * EXPERT_BYTES) as u64);
        for (case, prompt, limit) in cache_prompts().into_iter().chain(additional_prompts()) {
            let mut modes = [DraftMode::Fixed(0), DraftMode::Fixed(7), DraftMode::Auto];
            for round in 0..=rounds {
                for draft in modes {
                    for l in &mut engine.layers {
                        l.cache.invalidate();
                    }
                    engine.set_cache_policy(CachePolicy::Adaptive);
                    let r = engine.generate(&[("user", &prompt)], limit, draft, |_, _| true)?;
                    let control = controls
                        .entry(case)
                        .or_insert_with(|| (r.tokens.clone(), r.eos));
                    let exact = r.tokens == control.0 && r.eos == control.1;
                    let per_layer = engine
                        .layers
                        .iter()
                        .map(|l| l.cache.misses)
                        .collect::<Vec<_>>();
                    let d = &engine.profiler.stats;
                    let row = json!({"case":case,"layout":layout,"round":round,"draft":draft,
                        "physical":physical,"layer_misses":per_layer,"exact":exact,
                        "adapter":Gpu::open().name(),"report":r});
                    writeln!(file, "{row}")?;
                    eprintln!(
                        "{case} {layout:?} {round} {draft:?} {:.2} tok/s {} misses exact={exact}",
                        r.decode_per_second, r.decode_misses
                    );
                    ensure!(exact && r.cache_layout == layout && r.cached == 0 && !r.cancelled);
                    ensure!(
                        r.decode_route_readbacks == 0
                            && d.gpu_fills == r.decode_misses
                            && d.result_readbacks == d.batches
                    );
                    ensure!(r.decode_uploaded_bytes == r.decode_misses * EXPERT_BYTES as u64);
                    ensure!(
                        r.misses == per_layer.iter().sum::<u64>()
                            && r.uploaded_bytes == r.misses * EXPERT_BYTES as u64
                    );
                    if let DraftMode::Fixed(width) = draft {
                        let counts = (r.accepted, r.proposed, r.state_repairs, d.tokens, d.batches);
                        assert_eq!(*stats.entry((case, width)).or_insert(counts), counts);
                    }
                }
                if round > 0 {
                    modes.rotate_left(1);
                }
            }
        }
        drop(engine);
        Gpu::open()
            .raw_device
            .poll(wgpu::PollType::wait_indefinitely())?;
    }
    Ok(())
}

/// Save token-major top-8 selections per layer for the fixed synthetic
/// prompts. This uses no chat history and runs outside the timing harness.
#[test]
#[ignore = "manual route trace, requires the local Qwen4 GGUF and Vulkan"]
fn trace_residency() -> Result<()> {
    let Ok(path) = env::var("MOE_TRACE_FILE") else {
        return Ok(());
    };
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let mut engine = Engine::load(Path::new(DEFAULT_DIR), DEFAULT_SLOTS)?;
    for (case, prompt, limit) in cache_prompts() {
        let mut layers = vec![Vec::<u8>::new(); LAYERS];
        let report = engine.generate(&[("user", &prompt)], limit, 0, |r, e| {
            if r.prefill_layer == 0 {
                for (out, l) in layers.iter_mut().zip(&e.layers) {
                    out.extend(l.latest.iter().map(|&id| id as u8));
                }
            }
            true
        })?;
        let steps = report.tokens.len() + usize::from(report.eos) - 1;
        assert!(
            layers
                .iter()
                .all(|row| row.len() == (report.prompt_tokens + steps) * TOP)
        );
        let row = json!({"case":case,"prompt":report.prompt_tokens,"steps":steps,"layers":layers});
        writeln!(file, "{row}")?;
        eprintln!("{case} {} + {steps}", report.prompt_tokens);
    }
    Ok(())
}

/// Matched trials with a fixed routing mode, identical model and fixed VRAM
/// budget. A second request on the same slots exercises warm prompt scheduling.
#[test]
#[ignore = "manual cache benchmark with the local Qwen4 GGUF and Vulkan"]
fn compare_residency() -> Result<()> {
    let Ok(path) = env::var("MOE_CACHE_FILE") else {
        return Ok(());
    };
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "3".into())
        .parse::<usize>()?;
    let banks = env::var("MOE_GPU_LAYERS")
        .unwrap_or_else(|_| LAYERS.to_string())
        .parse()?;
    let slots = env::var("MOE_SLOTS")
        .unwrap_or_else(|_| DEFAULT_SLOTS.to_string())
        .parse()?;
    ensure!(rounds > 0, "expected at least one round");
    let mut engine = Engine::load(Path::new(DEFAULT_DIR), slots)?;
    engine.set_gpu_layers(banks)?;
    for (case, prompt, limit) in cache_prompts() {
        if env::var("MOE_CASE").is_ok_and(|v| !v.split(',').any(|c| c == case)) {
            continue;
        }
        let mut modes = [CachePolicy::Lru, CachePolicy::Adaptive];
        let mut expected = None;
        for round in 0..=rounds {
            for policy in modes {
                for layer in &mut engine.layers {
                    layer.cache = cache::Cache::new(slots);
                }
                engine.set_cache_policy(policy);
                let repeat = case == "log" && round > 0;
                for warm in [false, true].into_iter().take(1 + usize::from(repeat)) {
                    let r = engine.generate(&[("user", &prompt)], limit, 0, |_, _| true)?;
                    let control = expected.get_or_insert_with(|| (r.tokens.clone(), r.eos));
                    assert_eq!(&r.tokens, &control.0, "{case} {policy:?}");
                    assert_eq!(r.eos, control.1);
                    let d = &engine.profiler.stats;
                    let steps = r.tokens.len() + usize::from(r.eos) - 1;
                    assert_eq!(d.route_readbacks, (steps * (LAYERS - banks)) as u64);
                    assert_eq!(d.result_readbacks, steps as u64);
                    assert_eq!(
                        r.hits + r.misses,
                        ((r.prompt_tokens + steps) * LAYERS * TOP) as u64
                    );
                    if round == 0 {
                        continue;
                    }
                    let fills = d.uploaded_bytes / EXPERT_BYTES as u64;
                    assert_eq!(r.cache_policy, policy);
                    assert_eq!(r.decode_misses, fills);
                    assert_eq!(
                        r.decode_hits + r.decode_misses,
                        (steps * LAYERS * TOP) as u64
                    );
                    if banks == LAYERS {
                        assert_eq!(fills, d.gpu_fills);
                    }
                    let row = json!({"case":case,"round":round,"warm":warm,"policy":policy,
                      "gpu_layers":banks,"adapter":Gpu::open().name(),"slots":slots,"steps":steps,
                      "prefill_misses":r.misses-fills,"decode_misses":fills,"decode_bytes":d.uploaded_bytes,
                      "decode_route_readbacks":d.route_readbacks,"gpu_fills":d.gpu_fills,"report":r});
                    writeln!(file, "{row}")?;
                    eprintln!(
                        "{case} {policy:?} {round} {} · {:.1} prefill · {:.2} decode · {fills} decode misses",
                        if warm { "warm" } else { "cold" },
                        r.prefill_per_second,
                        r.decode_per_second
                    );
                }
            }
            modes.reverse();
        }
    }
    Ok(())
}

/// Compile once, keep weights fixed and vary only the prompt projections.
/// Report divergence instead of assuming mixed precision is token-identical.
#[test]
#[ignore = "manual prefill comparison, requires Qwen4 GGUF and Vulkan"]
fn compare_prefill() -> Result<()> {
    let Ok(path) = env::var("MOE_PREFILL_FILE") else {
        return Ok(());
    };
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "3".into())
        .parse::<usize>()?;
    let banks = env::var("MOE_GPU_LAYERS")
        .unwrap_or_else(|_| LAYERS.to_string())
        .parse()?;
    let list = env::var("MOE_PREFILL_MODES").unwrap_or_else(|_| "standard,tiled,f16".into());
    let modes = list
        .split(',')
        .map(str::parse::<PrefillKernel>)
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        rounds > 0 && modes.first() == Some(&PrefillKernel::Standard) && modes.len() > 1,
        "provide at least one round, standard first and at least one alternative"
    );
    if modes.contains(&PrefillKernel::Matrix) {
        PrefillKernel::Matrix.gpu()?;
    }
    let mut engine = Engine::load(Path::new(DEFAULT_DIR), DEFAULT_SLOTS)?;
    let mut pipelines = modes
        .iter()
        .map(|&k| Ok((k, k.compile(&engine.graph)?)))
        .collect::<Result<Vec<_>>>()?;
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    engine.set_gpu_layers(banks)?;
    let selected = env::var("MOE_CASE").unwrap_or_else(|_| "primes,log".into());
    let mut cases = cache_prompts().to_vec();
    // Synthetic single-token padding keeps the chat template within the
    // desired size, including a batch crossing the 768-row boundary.
    for (case, count) in [
        ("edge64", 64usize),
        ("edge65", 65),
        ("edge128", 128),
        ("edge257", 257),
        ("edge769", 769),
    ] {
        if selected.split(',').any(|v| v == case) {
            cases.push((case, padded_prompt(&engine, count)?, 8));
        }
    }
    for (case, prompt, limit) in cases {
        if !selected.split(',').any(|x| x == case) {
            continue;
        }
        let mut control = None;
        let mut answers = std::collections::BTreeMap::new();
        for round in 0..=rounds {
            for (mode, pipe) in &pipelines {
                engine.use_prefill(*mode, pipe.as_ref());
                for l in &mut engine.layers {
                    l.cache = cache::Cache::new(DEFAULT_SLOTS);
                }
                engine.set_cache_policy(CachePolicy::Adaptive);
                let r = engine.generate(&[("user", &prompt)], limit, 0, |_, _| true)?;
                ensure!(
                    !r.cancelled
                        && !r.tokens.is_empty()
                        && r.cached == 0
                        && r.prefill_kernel == *mode
                );
                let baseline = control.get_or_insert_with(|| (r.tokens.clone(), r.eos));
                let tiled = if *mode == PrefillKernel::Standard {
                    0
                } else {
                    let rem = r.prompt_tokens % engine.prefill_batch;
                    r.prompt_tokens - if rem < prefill::MIN_ROWS { rem } else { 0 }
                };
                assert_eq!(r.tiled_prompt_tokens, tiled);
                if tiled == 0 {
                    assert_eq!((&r.tokens, r.eos), (&baseline.0, baseline.1));
                }
                let expected = answers
                    .entry(format!("{mode:?}"))
                    .or_insert_with(|| (r.tokens.clone(), r.eos));
                assert_eq!(
                    (&r.tokens, r.eos),
                    (&expected.0, expected.1),
                    "{case} {mode:?} unstable"
                );
                let common = r
                    .tokens
                    .iter()
                    .zip(&baseline.0)
                    .take_while(|(a, b)| a == b)
                    .count();
                let exact = r.tokens == baseline.0 && r.eos == baseline.1;
                let check = match case {
                    v if v.starts_with("edge") => Some(r.output.trim() == "583"),
                    "log" => Some(r.output.contains("119")),
                    "primes" => Some(
                        r.output
                            .split(|c: char| !c.is_ascii_digit())
                            .filter_map(|n| n.parse::<u32>().ok())
                            .collect::<Vec<_>>()
                            == [2, 3, 5, 7, 11, 13, 17, 19],
                    ),
                    _ => None,
                };
                eprintln!(
                    "{case} {mode:?} {round} · {:.2} prefill · {:.2} decode · exact={exact} shared={common}/{} check={check:?}",
                    r.prefill_per_second,
                    r.decode_per_second,
                    r.tokens.len()
                );
                if round > 0 {
                    let row = json!({"case":case,"round":round,"kernel":mode,"gpu_layers":banks,
                        "adapter":Gpu::open().name(),"slots":DEFAULT_SLOTS,"common":common,"exact":exact,"check":check,"report":r});
                    writeln!(file, "{row}")?;
                }
            }
            if round > 0 {
                pipelines.rotate_left(1);
            }
        }
        pipelines.sort_by_key(|(mode, _)| modes.iter().position(|v| v == mode).unwrap());
    }
    Ok(())
}

/// Diagnostic only. Feed recorded greedy tokens back through the verifier.
/// No draft network, rollback copies, rejected proposals or replay costs.
/// Measures an optimistic rate for this exact verification path and workload.
#[test]
#[ignore = "manual verification timing with the local Qwen4 GGUF and Vulkan"]
fn verification_ceiling() -> Result<()> {
    let Ok(path) = env::var("MOE_VERIFY_FILE") else {
        return Ok(());
    };
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut engine =
        Engine::load_with_prefill(Path::new(DEFAULT_DIR), DEFAULT_SLOTS, PrefillKernel::F16)?;
    engine.set_gpu_layers(LAYERS)?;
    let prompt = log_prompt();
    let messages = [("user", prompt.as_str())];
    let mut input = engine.tokenizer.chat(&messages)?;
    let start = input.len();
    engine.set_cache_policy(CachePolicy::Adaptive);
    let greedy = engine.generate(&messages, 256, 0, |_, _| true)?;
    ensure!(greedy.eos && greedy.output.contains("119"));
    input.extend(&greedy.tokens);
    let mut modes = [1, 2, 4, 8];
    for round in 0..=4 {
        for width in modes {
            for layer in &mut engine.layers {
                layer.cache = cache::Cache::new(DEFAULT_SLOTS);
            }
            engine.set_cache_policy(CachePolicy::Adaptive);
            engine.reset(false);
            let first = engine.batch(&input, 0, start, 1)?;
            assert_eq!(first[0], input[start]);
            for layer in &mut engine.layers {
                layer.cache.begin_decode();
            }
            engine.profiler.stats = Timings::default();
            let time = Instant::now();
            let mut pos = start;
            while pos < input.len() {
                let n = width.min(input.len() - pos);
                let predicted = engine.batch(&input, pos, n, n)?;
                for (offset, &id) in predicted.iter().enumerate() {
                    let i = pos + offset + 1;
                    if i == input.len() {
                        assert!(matches!(id, 248044 | 248046));
                    } else {
                        assert_eq!(id, input[i], "width {width} at {i}");
                    }
                }
                pos += n;
            }
            let seconds = time.elapsed().as_secs_f64();
            let speed = greedy.tokens.len() as f64 / seconds;
            let stats = &engine.profiler.stats;
            assert_eq!(stats.tokens as usize, greedy.tokens.len());
            if round > 0 {
                let record = json!({"round":round,"width":width,"rate":speed,"stats":stats,
                    "adapter":Gpu::open().name(),"prefill_kernel":engine.prefill_kernel()});
                writeln!(file, "{record}")?;
            }
            eprintln!(
                "{round} width={width} {speed:.2} tokens/s · {} routing waits · {} MiB",
                stats.route_readbacks,
                stats.uploaded_bytes >> 20
            );
        }
        if round > 0 {
            modes.rotate_left(1);
        }
    }
    Ok(())
}

#[test]
#[ignore = "manual narrow expert comparison with Qwen4 and Vulkan"]
fn compare_expert_lanes() -> Result<()> {
    let Ok(path) = env::var("MOE_LANES_FILE") else {
        return Ok(());
    };
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    ensure!(Gpu::open().subgroup_reductions());
    let mut engine = Engine::load_with_layout(
        Path::new(DEFAULT_DIR),
        DEFAULT_SLOTS,
        PrefillKernel::F16,
        CacheLayout::Profiled,
    )?;
    engine.enable_dflash(Path::new(DRAFT_DIR))?;
    engine.set_gpu_layers(LAYERS)?;
    for (case, prompt, limit) in cache_prompts()
        .into_iter()
        .filter(|(case, _, _)| *case != "log")
    {
        let mut control = None;
        let mut order = [64, 32, 16];
        for round in 0..=4 {
            let profile = round == 4;
            engine.set_profiling(profile);
            for draft in [DraftMode::Fixed(0), DraftMode::Auto] {
                for lanes in order {
                    for layer in &mut engine.layers {
                        layer.expert_lanes(&engine.graph, lanes);
                        layer.cache.invalidate();
                    }
                    engine.set_cache_policy(CachePolicy::Adaptive);
                    let r =
                        engine.generate(&[("user", &prompt)], limit.min(64), draft, |_, _| true)?;
                    let expected = control.get_or_insert_with(|| (r.tokens.clone(), r.eos));
                    let exact = r.tokens == expected.0 && r.eos == expected.1;
                    let advances = (r.tokens.len() + usize::from(r.eos)).saturating_sub(1);
                    let row = json!({"case":case,"round":round,"lanes":lanes,"draft":draft,"profile":profile,
                        "exact":exact,"advances":advances,"adapter":Gpu::open().name(),"report":r});
                    writeln!(file, "{row}")?;
                    eprintln!(
                        "{case} {round} {draft:?} lanes={lanes} {:.2} tg exact={exact}",
                        r.decode_per_second
                    );
                    ensure!(
                        r.cached == 0
                            && !r.cancelled
                            && r.decode_route_readbacks == 0
                            && r.expert_matrix_rows == 0
                    );
                }
            }
            if round > 0 {
                order.rotate_left(1);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "manual subgroup reduction timing with Qwen4 GGUF and Vulkan"]
fn compare_reductions() -> Result<()> {
    let Ok(path) = env::var("MOE_REDUCTIONS_FILE") else {
        return Ok(());
    };
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    ensure!(Gpu::open().subgroup_reductions());
    let mut engine =
        Engine::load_with_prefill(Path::new(DEFAULT_DIR), DEFAULT_SLOTS, PrefillKernel::F16)?;
    engine.set_gpu_layers(LAYERS)?;
    let mut modes = [
        ("standard", false, false),
        ("experts", false, true),
        ("dense", true, false),
        ("both", true, true),
    ];
    let mut baseline = None;
    let prompt = log_prompt();
    for round in 0..=5 {
        engine.set_profiling(round == 5);
        for (name, dense, experts) in modes {
            for l in &mut engine.layers {
                l.cache = cache::Cache::new(DEFAULT_SLOTS);
                l.reductions(&engine.graph, dense, experts);
            }
            engine.head.reductions(&engine.graph, dense);
            engine.set_cache_policy(CachePolicy::Adaptive);
            let r = engine.generate(&[("user", &prompt)], 256, 0, |_, _| true)?;
            let reference = baseline
                .get_or_insert_with(|| (r.tokens.clone(), r.eos, r.misses, r.decode_misses));
            assert!(r.output.contains("119") && r.eos);
            assert_eq!(
                (&r.tokens, r.eos, r.misses, r.decode_misses),
                (&reference.0, reference.1, reference.2, reference.3),
                "{name}"
            );
            eprintln!(
                "{round} {name} pp {:.2} tg {:.2} · {} misses",
                r.prefill_per_second, r.decode_per_second, r.decode_misses
            );
            if round > 0 {
                let row = json!({"round":round,"mode":name,"profile":round==5,"adapter":Gpu::open().name(),"report":r});
                writeln!(file, "{row}")?;
            }
        }
        if round > 0 {
            modes.rotate_left(1);
        }
    }
    Ok(())
}

/// Alternate full and reduced heads on the same packed banks. The target
/// remains full vocabulary for prefill, greedy decode and verification.
#[test]
#[ignore = "manual Qwen4 DFlash draft vocabulary comparison on Vulkan"]
fn compare_draft_vocab() -> Result<()> {
    let Ok(path) = env::var("MOE_VOCAB_FILE") else {
        return Ok(());
    };
    let variant = env::var("MOE_VOCAB_VARIANT")
        .unwrap_or_else(|_| "reduced".into())
        .parse::<DraftVocab>()?;
    ensure!(
        variant != DraftVocab::Full,
        "choose reduced or guarded against full"
    );
    compare_dflash_pair(
        path,
        [
            (DraftVocab::Full, VerifyWindow::Full, false),
            (variant, VerifyWindow::Full, false),
        ],
    )
}

#[test]
#[ignore = "manual Qwen4 DFlash verification width comparison on Vulkan"]
fn compare_verify_window() -> Result<()> {
    let path = env::var("MOE_WINDOW_FILE")?;
    let vocab = env::var("MOE_WINDOW_VOCAB")
        .unwrap_or_else(|_| "full".into())
        .parse::<DraftVocab>()?;
    compare_dflash_pair(
        path,
        [
            (vocab, VerifyWindow::Full, false),
            (vocab, VerifyWindow::Adaptive, false),
        ],
    )
}

#[test]
#[ignore = "manual Qwen4 recurrent state comparison on Vulkan"]
fn compare_recovery() -> Result<()> {
    compare_dflash_pair(
        env::var("MOE_RECOVERY_FILE")?,
        [
            (DraftVocab::Full, VerifyWindow::Adaptive, true),
            (DraftVocab::Full, VerifyWindow::Adaptive, false),
        ],
    )
}

pub(super) fn decode_cases() -> impl Iterator<Item = (&'static str, String, usize)> {
    let zh = (
        "zh",
        "请用中文解释日落时天空为什么变成橙色。请用小学生能理解的语言，举一个例子。".to_string(),
        128,
    );
    cache_prompts()
        .into_iter()
        .chain(additional_prompts())
        .chain([zh,
            ("python", "Write a Python function that groups words by their first letter, keeps duplicates, and sorts each group. Include a small test.".to_string(), 128),
            ("zh_math", "一个农场有鸡和兔子共三十五只，数一数共有九十四条腿。请用中文一步一步解释如何算出鸡和兔子的数量。".to_string(), 128),
        ])
}

#[test]
#[ignore = "manual matched short-window decode trials with Qwen4, DFlash 2 and Vulkan"]
fn compare_short_windows() -> Result<()> {
    let path = env::var("MOE_SHORT_WINDOW_FILE")?;
    let compare_experts = env::var("MOE_COMPARE_DECODE_EXPERTS").as_deref() == Ok("1");
    let schedule = env::var("MOE_COMPARE_SCHEDULE").as_deref() == Ok("1");
    let recording = env::var("MOE_COMPARE_RECORDING").as_deref() == Ok("1");
    let inline = env::var("MOE_COMPARE_INLINE").as_deref() == Ok("1");
    let kernels = env::var("MOE_COMPARE_KERNELS").as_deref() == Ok("1");
    let packed = env::var("MOE_COMPARE_PACKED").as_deref() == Ok("1");
    let blocks = env::var("MOE_COMPARE_BLOCKS").as_deref() == Ok("1");
    ensure!(
        [
            compare_experts,
            schedule,
            recording,
            kernels,
            blocks,
            packed
        ]
        .into_iter()
        .filter(|&v| v)
        .count()
            <= 1,
        "choose one comparison axis"
    );
    ensure!(!inline || recording, "inline comparison requires recording");
    // The packed comparison holds both previous block optimizations fixed.
    let blocks = blocks || packed;
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "4".into())
        .parse::<usize>()?;
    let limit = env::var("MOE_MAX_TOKENS")
        .unwrap_or_else(|_| "96".into())
        .parse::<usize>()?;
    let selected = env::var("MOE_CASE").unwrap_or_else(|_| "log".into());
    let draft = env::var("MOE_DRAFT")
        .unwrap_or_else(|_| "7".into())
        .parse::<DraftMode>()?;
    let isolate = env::var("MOE_ISOLATE").as_deref() == Ok("1");
    ensure!(
        !isolate || !(compare_experts || recording || packed),
        "no isolated variants for this comparison"
    );
    // The full set of 40 GPU routing banks needs about 12 GiB of host memory.
    let gpu_layers = env::var("MOE_GPU_LAYERS")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()?;
    let slots = env::var("MOE_SLOTS")
        .unwrap_or_else(|_| DEFAULT_SLOTS.to_string())
        .parse::<usize>()?;
    ensure!(rounds > 0 && limit > 1 && gpu_layers <= LAYERS);
    let cases: Vec<_> = decode_cases()
        .filter(|(case, _, _)| selected.split(',').any(|s| s == *case))
        .collect();
    ensure!(
        cases.len() == selected.split(',').count(),
        "select distinct, known MOE_CASE values"
    );
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let mut engine = Engine::load_configured(
        Path::new(DEFAULT_DIR),
        LoadOptions {
            short_windows: true,
            slots: SlotCount::Fixed(slots),
            cache_layout: CacheLayout::Profiled,
            prefill_kernel: PrefillKernel::F16,
            expert_kernel: ExpertKernel::Matrix,
            gpu_layers,
            dflash: true,
            ..Default::default()
        },
    )?
    .engine;
    engine.set_verify_window(VerifyWindow::Adaptive)?;
    for (case, prompt, cap) in cases {
        let mut reference = None;
        let short = compare_experts || schedule || recording || kernels || blocks;
        // The five-way kernel experiment includes packed cache moves.
        // A separate paired run measures just the selected release kernels.
        let treatment = if kernels && !isolate {
            "selected"
        } else {
            "combined"
        };
        let mut order = vec![("original", short, short), (treatment, true, true)];
        if isolate && blocks {
            order.extend([("hyper", true, true), ("dense", true, true)]);
        } else if isolate && kernels {
            order.extend([
                ("rank", true, true),
                ("moves", true, true),
                ("greedy", true, true),
            ]);
        } else if isolate && schedule {
            order.extend([("fusion", true, true), ("grouped", true, true)]);
        } else if isolate {
            order.extend([("projection", true, false), ("delta", false, true)]);
        }
        for round in 0..=rounds + 1 {
            let profile = round > rounds;
            engine.set_profiling(profile);
            for &(variant, projection, delta) in &order {
                // The historical short-window experiment never changes the expert path.
                let fast_experts = blocks
                    || kernels
                    || recording
                    || schedule
                    || (compare_experts && variant == "combined");
                engine.graph.disable_decode_experts = !fast_experts;
                engine.graph.fuse_decode = blocks
                    || kernels
                    || recording
                    || schedule && matches!(variant, "combined" | "fusion");
                engine.graph.group_decode = blocks
                    || kernels
                    || recording
                    || schedule && matches!(variant, "combined" | "grouped");
                let ahead = blocks || kernels || recording && (inline || variant == "combined");
                let rank = blocks || kernels && matches!(variant, "combined" | "selected" | "rank");
                let moves = kernels && matches!(variant, "combined" | "moves");
                let greedy =
                    blocks || kernels && matches!(variant, "combined" | "selected" | "greedy");
                let hyper = packed || blocks && matches!(variant, "combined" | "hyper");
                let dense = packed || blocks && matches!(variant, "combined" | "dense");
                let packed_q8 = packed && variant == "combined";
                engine.graph.projection_modes = (hyper, dense, packed_q8);
                engine.graph.disable_lookahead = !ahead;
                engine.graph.inline_commit = inline && variant == "combined";
                for l in &mut engine.layers {
                    // Discard demand-filled slots only. Resident GPU kernels
                    // still read the identity slots populated at model load.
                    l.cache.invalidate();
                    l.select_window(&engine.graph, projection, delta);
                    l.select_decode_kernels(&engine.graph, rank, moves, greedy);
                }
                engine.set_cache_policy(CachePolicy::Adaptive);
                engine.head.select_window(&engine.graph, projection);
                engine
                    .drafter
                    .as_mut()
                    .unwrap()
                    .select_window(&engine.graph, projection);
                // Count how often a slot's weights are reused in a layer.
                // Keep the extra accounting out of the timed rounds.
                let mut reuse = [[0usize; BATCH]; BATCH];
                let mut last_rows = 0;
                let wall = Instant::now();
                let mut r = engine.generate(
                    &[("user", &prompt)],
                    limit.min(cap),
                    draft,
                    |report, engine| {
                        if profile && compare_experts && report.decode_rows > last_rows {
                            let width = (report.decode_rows - last_rows) as usize;
                            last_rows = report.decode_rows;
                            for layer in &engine.layers {
                                assert_eq!(layer.latest.len(), width * TOP);
                                let mut counts = [0usize; EXPERTS];
                                for &id in &layer.latest {
                                    counts[id] += 1;
                                }
                                for count in counts.into_iter().filter(|&v| v > 0) {
                                    reuse[width - 1][count - 1] += 1;
                                }
                            }
                        }
                        true
                    },
                )?;
                let wait = Instant::now();
                engine
                    .graph
                    .device
                    .poll(wgpu::PollType::wait_indefinitely())?;
                let tail_ms = ms(wait);
                let wall_ms = ms(wall);
                r.short_windows = projection && delta;
                let control = reference.get_or_insert_with(|| (r.tokens.clone(), r.eos));
                let exact = (&r.tokens, r.eos) == (&control.0, control.1);
                let advances = (r.tokens.len() + usize::from(r.eos)).saturating_sub(1);
                ensure!(advances > 0 && !r.cancelled && r.cached == 0);
                ensure!(gpu_layers < LAYERS || r.decode_route_readbacks == 0);
                ensure!(r.decode_rows == (advances + r.proposed - r.accepted) as u64);
                ensure!(
                    r.decode_windows
                        .iter()
                        .enumerate()
                        .map(|(i, n)| (i + 1) * n)
                        .sum::<usize>()
                        == r.decode_rows as usize
                );
                ensure!(r.decode_windows[1..].iter().sum::<usize>() == r.state_commits);
                let batches = r.decode_windows.iter().sum::<usize>() as u64;
                let mut expected_prepared = 0;
                let mut expected_hits = 0;
                if ahead && !engine.profiler.has_gpu_timers() && gpu_layers == LAYERS {
                    for (idx, &runs) in r.decode_windows.iter().enumerate() {
                        if engine.layers.iter().all(|l| l.cache.fits_window(idx + 1)) {
                            expected_prepared += runs as u64;
                            expected_hits += runs.saturating_sub(1) as u64;
                        }
                    }
                }
                ensure!(
                    r.prepared_buffers == expected_prepared && r.recorded_ahead == expected_hits,
                    "unexpected lookahead counters for {case} {variant}"
                );
                let commits = if engine.graph.inline_commit {
                    expected_prepared.saturating_sub(r.decode_windows[0] as u64)
                } else {
                    0
                };
                ensure!(r.inline_commits as u64 == commits);
                // The compact plan removes four dispatches per layer. With
                // subgroup support both stream mixers save one more each and
                // each recurrent layer folds two rate operations into QKV.
                let projection_fusion =
                    engine.graph.fuse_decode && engine.graph.recurrent_projection();
                let saved_per_pass = if projection_fusion {
                    6 * LAYERS + 2 * (LAYERS - LAYERS / 4)
                } else if engine.graph.fuse_decode {
                    4 * LAYERS
                } else {
                    0
                };
                ensure!(r.fused_dispatches == batches * saved_per_pass as u64);
                if !engine.graph.group_decode || engine.profiler.has_gpu_timers() {
                    ensure!(r.saved_compute_passes == 0);
                } else if engine.layers[..gpu_layers]
                    .iter()
                    .all(|l| l.cache.fits_window(BATCH))
                {
                    let saved = (4 * gpu_layers).saturating_sub(1) + LAYERS - gpu_layers;
                    ensure!(r.saved_compute_passes == batches * saved as u64);
                }
                if profile && compare_experts {
                    for (i, row) in reuse.iter().enumerate() {
                        ensure!(
                            row.iter()
                                .enumerate()
                                .map(|(j, hits)| (j + 1) * hits)
                                .sum::<usize>()
                                == r.decode_windows[i] * (i + 1) * TOP * LAYERS
                        );
                    }
                }
                let row = json!({"case":case,"draft":draft,"slots":slots,"round":round,"profile":profile,
                    "compare_experts":compare_experts,"fast_experts":fast_experts,
                    "schedule":schedule, "fused":engine.graph.fuse_decode, "grouped":engine.graph.group_decode,
                    "projection_fusion":projection_fusion,
                    "recording":recording, "ahead":ahead, "wall_ms":wall_ms,
                    "compare_inline":inline, "inline":engine.graph.inline_commit,
                    "kernels":kernels, "rank":rank, "moves":moves, "greedy":greedy,
                    "blocks":blocks, "hyper":hyper, "dense":dense, "subgroups":Gpu::open().subgroup_reductions(),
                    "compare_packed":packed, "packed_q8":packed_q8,
                    "reuse":(profile && compare_experts).then_some(reuse),
                    "variant":variant,"gpu_layers":gpu_layers,"advances":advances,"tail_ms":tail_ms,
                    "adapter":Gpu::open().name(),"exact":exact,"report":r});
                writeln!(file, "{row}")?;
                eprintln!(
                    "{case} {round} {variant} {:.2} tok/s {:?} exact={exact}",
                    advances as f64 * 1000. / (r.decode_ms + tail_ms),
                    r.decode_windows
                );
                ensure!(exact, "{case} output changed for {variant}");
            }
            if round > 0 {
                order.rotate_left(1);
            }
        }
    }
    Ok(())
}

fn compare_dflash_pair(
    path: String,
    settings: [(DraftVocab, VerifyWindow, bool); 2],
) -> Result<()> {
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "3".into())
        .parse::<usize>()?;
    let limit = env::var("MOE_MAX_TOKENS")
        .unwrap_or_else(|_| "96".into())
        .parse::<usize>()?;
    let selected =
        env::var("MOE_CASE").unwrap_or_else(|_| "primes,log,code,story,json,explain,zh".into());
    ensure!(rounds > 0 && limit > 1);
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let mut engine = Engine::load_with_kernels(
        Path::new(DEFAULT_DIR),
        DEFAULT_SLOTS,
        PrefillKernel::F16,
        CacheLayout::Profiled,
        ExpertKernel::Matrix,
    )?;
    ensure!(engine.set_draft_vocab(DraftVocab::Reduced).is_err());
    ensure!(engine.set_verify_window(VerifyWindow::Adaptive).is_err());
    engine.enable_dflash(Path::new(DRAFT_DIR))?;
    engine.set_gpu_layers(LAYERS)?;
    engine.set_profiling(env::var("MOE_PAIR_PROFILE").as_deref() == Ok("1"));
    if settings.iter().any(|s| s.2) {
        for layer in &mut engine.layers {
            layer.prepare_snapshot(&engine.graph, &engine.weights);
        }
    }
    let mut cases = 0;
    for (case, prompt, max) in decode_cases() {
        if !selected.split(',').any(|s| s == case) {
            continue;
        }
        cases += 1;
        let mut reference = None;
        let mut order = [
            (DraftMode::Fixed(7), settings[0]),
            (DraftMode::Fixed(7), settings[1]),
            (DraftMode::Auto, settings[0]),
            (DraftMode::Auto, settings[1]),
        ];
        for round in 0..=rounds {
            let greedy = (round == 0).then_some((
                DraftMode::Fixed(0),
                (DraftVocab::Full, VerifyWindow::Full, false),
            ));
            for (draft, (vocab, window, snapshots)) in greedy.into_iter().chain(order) {
                for layer in &mut engine.layers {
                    if snapshots != engine.snapshots {
                        layer.swap_recovery();
                    }
                    layer.cache.invalidate();
                }
                engine.snapshots = snapshots;
                engine.set_cache_policy(CachePolicy::Adaptive);
                engine.set_draft_vocab(vocab)?;
                engine.set_verify_window(window)?;
                let r =
                    engine.generate(&[("user", &prompt)], limit.min(max), draft, |_, _| true)?;
                // The last block can end on EOS or the output limit with a
                // commit still queued. Charge that tail to both strategies.
                let wait = Instant::now();
                engine
                    .graph
                    .device
                    .poll(wgpu::PollType::wait_indefinitely())?;
                let tail_ms = ms(wait);
                let target = reference.get_or_insert_with(|| (r.tokens.clone(), r.eos));
                let exact = r.tokens == target.0 && r.eos == target.1;
                let advances = (r.tokens.len() + usize::from(r.eos)).saturating_sub(1);
                let recovery = if snapshots { "snapshot" } else { "journal" };
                let checkpoint_bytes: u64 = if snapshots {
                    engine
                        .layers
                        .iter()
                        .filter_map(|l| l.snapshot.as_ref())
                        .map(|s| s.size())
                        .sum::<u64>()
                        * (r.state_commits + r.state_repairs) as u64
                } else {
                    0
                };
                let row = json!({"case":case,"round":round,"draft":draft,"exact":exact,"advances":advances,
                    "recovery":recovery,"checkpoint_bytes":checkpoint_bytes,"tail_ms":tail_ms,
                    "adapter":Gpu::open().name(),"report":r});
                writeln!(file, "{row}")?;
                eprintln!(
                    "{case} {round} {draft:?} {vocab:?} {window:?} {recovery} {:.2} tok/s {:.2} ms/draft {}/{} accepted exact={exact}",
                    r.decode_per_second,
                    r.draft_ms / r.draft_calls.max(1) as f64,
                    r.accepted,
                    r.proposed
                );
                ensure!(exact && !r.cancelled && r.cached == 0 && r.decode_route_readbacks == 0);
                ensure!(
                    r.state_commits as u64 == r.gpu_verify_batches
                        && r.state_repairs <= r.state_commits
                        && r.replays == 0
                );
                ensure!(r.draft_vocab == vocab);
                ensure!(r.verify_window == window && r.trimmed_blocks <= r.skipped_proposals);
                ensure!(r.trimmed_blocks as u64 <= r.draft_calls);
                ensure!(window == VerifyWindow::Adaptive || r.skipped_proposals == 0);
                ensure!(
                    r.proposed + r.skipped_proposals <= r.draft_calls as usize * draft::PROPOSALS
                );
                ensure!(r.decode_rows == (advances + r.proposed - r.accepted) as u64);
                ensure!(r.draft_reduced_calls <= r.draft_calls);
                if r.draft_calls == 0 {
                    ensure!(r.draft_vocab_rows == 0);
                } else if vocab == DraftVocab::Full {
                    ensure!(r.draft_vocab_rows == device::VOCAB && r.draft_reduced_calls == 0);
                } else if vocab == DraftVocab::Reduced {
                    ensure!(r.draft_reduced_calls == r.draft_calls);
                    ensure!((24000..=draft_vocab::CAPACITY).contains(&r.draft_vocab_rows));
                } else {
                    ensure!(r.draft_reduced_calls < r.draft_calls);
                    ensure!(
                        r.draft_vocab_rows == device::VOCAB
                            || (24000..=draft_vocab::CAPACITY).contains(&r.draft_vocab_rows)
                    );
                }
            }
            if round > 0 {
                order.reverse();
                order.rotate_left(2);
            }
        }
    }
    ensure!(cases > 0, "select a known MOE_CASE");
    Ok(())
}

/// Compare actual neural proposals with plain greedy output from the same
/// graph. All verification, state recovery and selector time is included.
#[test]
#[ignore = "manual Qwen4 DFlash 2 validation and timing"]
fn compare_neural() -> Result<()> {
    let Ok(path) = env::var("MOE_DFLASH_FILE") else {
        return Ok(());
    };
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "1".into())
        .parse::<usize>()?;
    let banks = env::var("MOE_GPU_LAYERS")
        .unwrap_or_else(|_| LAYERS.to_string())
        .parse::<usize>()?;
    let selected = env::var("MOE_CASE").unwrap_or_else(|_| "primes,log".into());
    let mut engine =
        Engine::load_with_prefill(Path::new(DEFAULT_DIR), DEFAULT_SLOTS, PrefillKernel::F16)?;
    engine.enable_dflash(Path::new(DRAFT_DIR))?;
    engine.set_gpu_layers(banks)?;
    let auto = env::var("MOE_DFLASH_AUTO").as_deref() == Ok("1");
    // Pin the original prompt path when isolating verification costs.
    engine.set_prefill_routing(PrefillRouting::Cpu);
    let paired = env::var("MOE_COMPARE_VERIFY").as_deref() == Ok("1");
    let gpu_verify = env::var("MOE_CPU_VERIFY").as_deref() != Ok("1");
    if paired {
        ensure!(
            banks == LAYERS && gpu_verify,
            "use 40 routing layers for paired verification"
        );
    }
    // Keep the original suite intact. Add independent structured and prose
    // prompts only when explicitly selected for the drafting benchmark.
    for (case, prompt, limit) in cache_prompts().into_iter().chain(additional_prompts()) {
        if !selected.split(',').any(|s| s == case) {
            continue;
        }
        let mut control = None;
        let mut fixed_cache = None;
        let mut modes = vec![(DraftMode::Fixed(0), false)];
        if paired {
            modes.push((DraftMode::Fixed(7), false));
        }
        modes.push((DraftMode::Fixed(7), gpu_verify));
        if auto {
            if paired {
                modes.push((DraftMode::Auto, false));
            }
            modes.push((DraftMode::Auto, gpu_verify));
        }
        for round in 0..=rounds {
            for &(draft, route_window) in &modes {
                engine.graph.gpu_verify_routing = route_window;
                for l in &mut engine.layers {
                    l.cache = cache::Cache::new(DEFAULT_SLOTS);
                }
                engine.set_cache_policy(CachePolicy::Adaptive);
                let report = engine.generate(&[("user", &prompt)], limit, draft, |_, _| true)?;
                let expected = control.get_or_insert_with(|| (report.tokens.clone(), report.eos));
                let exact = (&report.tokens, report.eos) == (&expected.0, expected.1);
                let stats = &engine.profiler.stats;
                eprintln!(
                    "{case} round {round} {draft:?} GPU verify={route_window} · {:.2} pp · {:.2} tg · {}/{} accepted · {} replay · {:.1} draft ms · {} waits · exact {exact}",
                    report.prefill_per_second,
                    report.decode_per_second,
                    report.accepted,
                    report.proposed,
                    report.replays,
                    report.draft_ms,
                    stats.route_readbacks
                );
                let row = json!({"case":case,"round":round,"draft":draft,"gpu_layers":banks,
                    "gpu_verify":route_window,"exact":exact,"report":report,"stats":stats});
                writeln!(file, "{row}")?;
                assert!(exact && report.neural_draft == (draft != DraftMode::Fixed(0)));
                if paired {
                    if route_window {
                        assert_eq!(stats.route_readbacks, 0);
                        assert_eq!(stats.result_readbacks, stats.batches);
                        assert_eq!(stats.gpu_fills, report.decode_misses);
                        assert_eq!(
                            stats.readback_bytes,
                            stats.tokens * (1 + LAYERS * TOP) as u64 * 4
                        );
                        assert!(
                            stats.gpu_verify_batches > 0
                                && stats.gpu_verify_rows >= 2 * stats.gpu_verify_batches
                        );
                    } else {
                        assert_eq!(stats.gpu_verify_batches, 0);
                    }
                    // Auto can take different paths when the timings change.
                    // Fixed windows must also match every physical slot,
                    // reuse counter, priority and final expert assignment.
                    if draft == DraftMode::Fixed(7) {
                        let caches: Vec<_> = engine
                            .layers
                            .iter()
                            .map(|l| (l.cache.clone(), l.latest.clone()))
                            .collect();
                        let observed = (
                            report.accepted,
                            report.proposed,
                            report.state_repairs,
                            report.decode_misses,
                            caches,
                        );
                        if let Some(expected) = &fixed_cache {
                            ensure!(
                                expected == &observed,
                                "{case}: fixed-window cache or proposal mismatch"
                            );
                        } else {
                            fixed_cache = Some(observed);
                        }
                    }
                }
                assert_eq!(report.auto_draft.is_some(), draft == DraftMode::Auto);
                if let Some(a) = report.auto_draft {
                    assert_eq!(a.greedy_steps + a.draft_batches, stats.batches as usize);
                    assert_eq!(
                        a.greedy_steps + a.draft_batches + report.accepted,
                        report.tokens.len() + usize::from(report.eos) - 1
                    );
                    assert_eq!(report.replays, 0);
                }
                if draft != DraftMode::Fixed(0) {
                    assert!(report.proposed > 0);
                }
            }
            if round > 0 {
                if paired {
                    modes.reverse();
                } else {
                    modes.rotate_left(1);
                }
            }
        }
    }
    Ok(())
}
