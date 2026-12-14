use super::*;
use std::path::Path;
mod batched_draft;
mod elastic;
mod migration;
mod overlap;
mod prefix;
mod wide;

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2 and a matrix-capable Vulkan adapter"]
fn concurrency_sweep() -> Result<()> {
    let loaded = Engine::load_batched(
        Path::new(q::DEFAULT_DIR),
        q::LoadOptions {
            kv_cache: q::KvCache::F16,
            slots: q::SlotCount::Fixed(112),
            cache_layout: q::CacheLayout::Profiled,
            prefill_kernel: q::PrefillKernel::F16,
            expert_kernel: q::ExpertKernel::Matrix,
            short_windows: true,
            gpu_layers: q::LAYERS,
            dflash: true,
            ..Default::default()
        },
        q::Concurrency::Auto,
    )?;
    let mut e = loaded.engine;
    let plan = e.context_plan();
    let capacity = plan.running_slots;
    eprintln!(
        "sweep adapter {} plan {:?} cache {:?}",
        crate::gpu::Gpu::open().name(),
        plan,
        loaded.cache_plan
    );
    assert_eq!(
        e.extra_session_bytes(),
        (capacity as u64 - 1) * plan.private_bytes_per_slot
    );
    let prompts = (0..BATCH)
        .map(|i| {
            let (lo, hi) = (i * 100 + 1, i * 100 + 99);
            format!("List all integers from {lo} to {hi} in ascending order separated by commas. Only the list.")
        })
        .collect::<Vec<_>>();
    let names = (0..BATCH).map(|i| format!("s{i}")).collect::<Vec<_>>();
    let inputs = prompts
        .iter()
        .map(|s| [("user", s.as_str())])
        .collect::<Vec<_>>();
    let req = |i: usize, draft| request(&names[i], &inputs[i], draft, 80);
    let mut reference = vec![];
    for i in 0..BATCH {
        let r = isolated(&mut e, req(i, 0))?;
        assert_eq!(r.tokens.len(), 80);
        reference.push(r.tokens);
    }
    let mut widths = vec![1, 2, 4, 8];
    widths.retain(|n| *n <= capacity);
    if !widths.contains(&capacity) {
        widths.push(capacity);
    }
    for trial in 1..=3 {
        for &width in &widths {
            let start = Instant::now();
            let before = e.pool_stats().unwrap();
            let mut output = vec![];
            for begin in (0..BATCH).step_by(width) {
                let jobs = (begin..(begin + width).min(BATCH))
                    .map(|i| e.admit(req(i, 0)).map(Option::unwrap))
                    .collect::<Result<Vec<_>>>()?;
                while jobs.iter().any(|&slot| !e.turn_done(slot)) {
                    e.tick()?;
                }
                output.extend(
                    jobs.iter()
                        .map(|&slot| e.finish_turn(slot, false).unwrap().tokens),
                );
            }
            let ms = q::ms(start);
            assert_eq!(output, reference, "trial {trial} width {width}");
            let p = e.pool_stats().unwrap();
            assert_eq!(p.backed_pages, 0);
            assert_eq!(p.shared_steps > before.shared_steps, width > 1);
            eprintln!(
                "scaling {}",
                serde_json::json!({
                    "width":width,"trial":trial,"tokens":BATCH*80,"ms":ms,"tokens_per_second":(BATCH*80) as f64*1000./ms,
                    "shared_steps":p.shared_steps-before.shared_steps,"shared_rows":p.shared_rows-before.shared_rows,
                    "peak_pages":p.peak_pages
                })
            );
        }
        widths.rotate_left(1);
    }
    if capacity >= 3 {
        let a = e.admit(req(0, 0))?.unwrap();
        e.tick()?;
        let long = " word".repeat(512);
        let long_input = [("user", long.as_str())];
        let b = e.admit(request("long", &long_input, 0, 80))?.unwrap();
        let c = e.admit(req(2, 0))?.unwrap();
        e.tick()?;
        let total = e.turn_report(b).unwrap().processed + e.turn_report(c).unwrap().processed;
        assert!(total <= 128);
        e.tick()?;
        assert_eq!(e.turn_report(a).unwrap().tokens.len(), 3);
        assert_eq!(e.turn_report(b).unwrap().processed, 128);
        assert_eq!(e.turn_report(c).unwrap().tokens.len(), 1);
        for slot in [b, c] {
            e.finish_turn(slot, true).unwrap();
        }
        while !e.turn_done(a) {
            e.tick()?;
        }
        assert_eq!(e.finish_turn(a, false).unwrap().tokens, reference[0]);
        for n in 3..=capacity {
            let mut jobs = (0..n)
                .map(|i| {
                    e.admit(req(i, if i % 3 == 0 { 0 } else { 7 }))
                        .map(Option::unwrap)
                })
                .collect::<Result<Vec<_>>>()?;
            e.tick()?;
            e.tick()?;
            let mid = n / 2;
            let dropped = jobs[mid];
            assert!(e.finish_turn(dropped, true).unwrap().cancelled);
            for _ in 0..3 {
                e.tick()?;
            }
            jobs[mid] = e.admit(req(mid, 7))?.unwrap();
            while jobs.iter().any(|&slot| !e.turn_done(slot)) {
                e.tick()?;
            }
            for (i, slot) in jobs.into_iter().enumerate() {
                let r = e.finish_turn(slot, false).unwrap();
                assert_eq!(r.tokens, reference[i], "mixed width {n}, slot {slot}");
                assert!(r.shared_steps > 0);
                assert_eq!(
                    r.decode_hits + r.decode_misses,
                    r.decode_rows * (q::TOP * q::LAYERS) as u64
                );
            }
            eprintln!("cancel + refill passed at {n} slots");
        }
    }
    Ok(())
}

fn request<'a>(
    id: &'a str,
    messages: &'a [(&'a str, &'a str)],
    draft: usize,
    limit: usize,
) -> Admission<'a> {
    Admission {
        session_id: Some(id),
        messages,
        limit,
        draft: draft.into(),
        cache_prompt: false,
        cache_policy: q::CachePolicy::Adaptive,
        expert_kernel: q::ExpertKernel::Matrix,
        cpu_expert_layers: 0,
        draft_vocab: q::DraftVocab::Reduced,
        verify_window: q::VerifyWindow::Adaptive,
        profile: false,
    }
}
fn isolated(e: &mut Engine, req: Admission<'_>) -> Result<Report> {
    let slot = e.admit(req)?.unwrap();
    while !e.turn_done(slot) {
        e.tick()?;
    }
    Ok(e.finish_turn(slot, false).unwrap())
}

fn accelerated() -> Result<Engine> {
    accelerated_slots(2)
}

fn accelerated_slots(slots: usize) -> Result<Engine> {
    Ok(Engine::load_batched(
        Path::new(q::DEFAULT_DIR),
        q::LoadOptions {
            kv_cache: q::KvCache::F16,
            slots: q::SlotCount::Fixed(128),
            cache_layout: q::CacheLayout::Profiled,
            prefill_kernel: q::PrefillKernel::F16,
            expert_kernel: q::ExpertKernel::Matrix,
            short_windows: true,
            gpu_layers: q::LAYERS,
            dflash: true,
            ..Default::default()
        },
        q::Concurrency::Fixed(slots),
    )?
    .engine)
}

#[test]
#[ignore = "local Qwen4 Q2_K, DFlash and cooperative matrix adapter"]
fn continuous_gpu() -> Result<()> {
    let mut e = accelerated()?;
    eprintln!("adapter: {}", crate::gpu::Gpu::open().name());
    assert_eq!(e.pool_stats().unwrap().backed_pages, 0);
    let a = [(
        "user",
        "Count up from 1 to 200 in order, separated by commas. No explanation.",
    )];
    let b = [(
        "user",
        "List the integers from 501 to 700 separated by commas. Only the list.",
    )];
    let c = [("user", "What is 19 + 23? Answer with the number.")];
    let mut reference = Vec::new();
    for (id, m) in [("a", &a), ("b", &b)] {
        let r = isolated(&mut e, request(id, m, 0, 80))?;
        eprintln!("solo {id}: {} tokens {:?}", r.tokens.len(), r.output);
        assert_eq!(r.tokens.len(), 80);
        reference.push(r.tokens);
    }
    for (da, db) in [(0, 0), (7, 7), (7, 0)].into_iter().cycle().take(9) {
        let start = Instant::now();
        let ra = isolated(&mut e, request("a", &a, da, 80))?;
        let rb = isolated(&mut e, request("b", &b, db, 80))?;
        let serial = start.elapsed();
        assert_eq!(ra.tokens, reference[0]);
        assert_eq!(rb.tokens, reference[1]);
        let start = Instant::now();
        let sa = e.admit(request("a", &a, da, 80))?.unwrap();
        e.tick()?;
        let sb = e.admit(request("b", &b, db, 80))?.unwrap();
        assert_ne!(sa, sb);
        assert_eq!(e.admit(request("c", &c, 0, 8))?, None);
        while !e.turn_done(sa) || !e.turn_done(sb) {
            e.tick()?;
        }
        let stats = e.pool_stats().unwrap();
        let x = e.finish_turn(sa, false).unwrap();
        let y = e.finish_turn(sb, false).unwrap();
        let elapsed = start.elapsed();
        eprintln!(
            "draft {da}/{db}, serial {:.2} t/s, batched {:.2} t/s, shared {}, {:?}, accepted {}/{} and {}/{}",
            160. / serial.as_secs_f64(),
            160. / elapsed.as_secs_f64(),
            x.shared_steps,
            stats,
            x.accepted,
            x.proposed,
            y.accepted,
            y.proposed
        );
        assert!(x.shared_steps > 0 && x.shared_steps == y.shared_steps);
        assert_eq!(x.tokens, ra.tokens);
        assert_eq!(y.tokens, rb.tokens);
        assert_eq!(e.pool_stats().unwrap().backed_pages, 0);
    }
    let sa = e.admit(request("a", &a, 0, 80))?.unwrap();
    e.tick()?;
    let full = e.context_plan().tokens - e.tokenizer.chat(&b)?.len();
    assert!(e.admit(request("b", &b, 0, full))?.is_none());
    let sb = e.admit(request("b", &b, 7, 80))?.unwrap();
    e.tick()?;
    e.tick()?;
    assert!(e.finish_turn(sb, true).unwrap().cancelled);
    let mut keep = request("c", &c, 7, 20);
    keep.cache_prompt = true;
    let sc = e.admit(keep)?.unwrap();
    assert_eq!(sb, sc);
    while !e.turn_done(sc) {
        e.tick()?;
    }
    let r = e.finish_turn(sc, false).unwrap();
    assert_eq!(r.output, "42");
    assert!(r.eos && r.shared_steps > 0);
    let follow = [
        c[0],
        ("assistant", "42"),
        ("user", "Double the answer. Reply with just the number."),
    ];
    let mut next = request("c", &follow, 7, 20);
    next.cache_prompt = true;
    let sc = e.admit(next)?.unwrap();
    assert_eq!(
        e.turn_report(sc).unwrap().cached,
        r.prompt_tokens + r.tokens.len()
    );
    while !e.turn_done(sc) {
        e.tick()?;
    }
    assert_eq!(e.finish_turn(sc, false).unwrap().output, "84");
    while !e.turn_done(sa) {
        e.tick()?;
    }
    assert_eq!(e.finish_turn(sa, false).unwrap().tokens, reference[0]);
    let long = format!(
        "{} Count upward from 1 to 20, separated by commas.",
        " blue".repeat(2060)
    );
    let m = [("user", long.as_str())];
    let solo = isolated(&mut e, request("long", &m, 0, 10))?;
    let sl = e.admit(request("long", &m, 0, 10))?.unwrap();
    while e.turn_report(sl).unwrap().tokens.is_empty() {
        e.tick()?;
    }
    let sb = e.admit(request("b", &b, 7, 16))?.unwrap();
    while !e.turn_done(sl) || !e.turn_done(sb) {
        e.tick()?;
    }
    let r = e.finish_turn(sl, false).unwrap();
    eprintln!(
        "long prompt {} tokens, answer {:?}, paired windows {}",
        r.prompt_tokens, r.output, r.shared_steps
    );
    assert!(r.prompt_tokens >= 2052 && r.shared_steps > 0);
    assert_eq!(r.tokens, solo.tokens);
    assert_eq!(e.finish_turn(sb, false).unwrap().tokens, reference[1][..16]);
    let text = [(
        "user",
        "Describe the tradeoffs in designing a railway station on a steep mountainside.",
    )];
    let words = isolated(&mut e, request("text", &text, 0, 54))?;
    let st = e.admit(request("text", &text, 7, 54))?.unwrap();
    let sb = e.admit(request("b", &b, 7, 80))?.unwrap();
    while !e.turn_done(st) || !e.turn_done(sb) {
        e.tick()?;
    }
    let mixed = e.finish_turn(st, false).unwrap();
    eprintln!(
        "prose: {} repairs across {} shared steps",
        mixed.state_repairs, mixed.shared_steps
    );
    assert_eq!(mixed.tokens, words.tokens);
    assert!(mixed.state_repairs > 0);
    assert_eq!(e.finish_turn(sb, false).unwrap().tokens, reference[1]);
    // Auto uses greedy calibration steps. Its fixed-draft peer can take
    // seven rows immediately, even with Auto's requested eight-row budget.
    let mut auto = request("a", &a, 7, 80);
    auto.draft = DraftMode::Auto;
    let sa = e.admit(auto)?.unwrap();
    let sb = e.admit(request("b", &b, 7, 80))?.unwrap();
    e.tick()?;
    e.tick()?;
    assert_eq!(e.turn_report(sb).unwrap().borrowed_rows, 3);
    while !e.turn_done(sa) || !e.turn_done(sb) {
        e.tick()?;
    }
    let live = e.finish_turn(sa, false).unwrap();
    assert_eq!(live.tokens, reference[0]);
    let stats = live.auto_draft.unwrap();
    assert_eq!(
        stats.greedy_steps + stats.draft_batches + live.accepted + 1,
        80
    );
    assert_eq!(e.finish_turn(sb, false).unwrap().tokens, reference[1]);
    // Cancel with unused guesses and replace the slot before its peer
    // consumes its own suffix. Neither chat may inherit the old guesses.
    let sa = e.admit(request("a", &a, 7, 80))?.unwrap();
    let sb = e.admit(request("b", &b, 7, 80))?.unwrap();
    e.tick()?;
    e.tick()?;
    assert_eq!(e.turns[sb].as_ref().unwrap().candidates.ids.len(), 3);
    assert!(e.finish_turn(sb, true).unwrap().cancelled);
    let sc = e.admit(request("c", &c, 7, 20))?.unwrap();
    assert_eq!(sc, sb);
    while !e.turn_done(sa) || !e.turn_done(sc) {
        e.tick()?;
    }
    let replacement = e.finish_turn(sc, false).unwrap();
    assert_eq!(replacement.output, "42");
    assert_eq!(replacement.reused_draft_steps, 0);
    let live = e.finish_turn(sa, false).unwrap();
    assert_eq!(live.tokens, reference[0]);
    assert!(live.reused_draft_steps > 0);
    let whole = e.admit(request("b", &b, 0, full))?.unwrap();
    let pool = e.pool_stats().unwrap();
    assert_eq!(pool.reserved_pages[whole], pool.capacity_pages);
    assert_eq!(pool.backed_pages, 0);
    e.finish_turn(whole, true);
    Ok(())
}

#[test]
#[ignore = "local Qwen4 Q2_K, DFlash and cooperative matrix adapter"]
fn continuous_windows() -> Result<()> {
    use q::DraftVocab::{Full, Reduced};
    let mut e = accelerated()?;
    eprintln!("adapter: {}", crate::gpu::Gpu::open().name());
    let a = [(
        "user",
        "Count up from 1 to 200 in order, separated by commas. No explanation.",
    )];
    let b = [(
        "user",
        "List the integers from 501 to 700 separated by commas. Only the list.",
    )];
    let text = [(
        "user",
        "Describe the tradeoffs in designing a railway station on a steep mountainside.",
    )];
    let text2 = [(
        "user",
        "Explain the history of tea cultivation and how the leaves are processed.",
    )];
    let n = 80;
    for (workload, left, right, vocab) in [
        ("count", &a, &b, Reduced),
        ("count", &a, &b, Full),
        ("mixed", &text, &b, Reduced),
        ("prose", &text, &text2, Reduced),
    ] {
        let ra = isolated(&mut e, request("a", left, 0, n))?;
        let rb = isolated(&mut e, request("b", right, 0, n))?;
        let mut run = |trial, mode: Option<Policy>| -> Result<()> {
            let start = Instant::now();
            let mut first = request("a", left, 7, n);
            let mut second = request("b", right, 7, n);
            first.draft_vocab = vocab;
            second.draft_vocab = vocab;
            let (x, y, name) = if let Some(policy) = mode {
                let sa = e.admit(first)?.unwrap();
                e.tick_with(policy)?;
                let sb = e.admit(second)?.unwrap();
                while !e.turn_done(sa) || !e.turn_done(sb) {
                    e.tick_with(policy)?;
                }
                (
                    e.finish_turn(sa, false).unwrap(),
                    e.finish_turn(sb, false).unwrap(),
                    match policy {
                        Policy::Dynamic => "dynamic",
                        Policy::Fixed => "fixed",
                    },
                )
            } else {
                (
                    isolated(&mut e, first)?,
                    isolated(&mut e, second)?,
                    "serial",
                )
            };
            let ms = q::ms(start);
            assert_eq!(
                (&x.tokens, x.eos),
                (&ra.tokens, ra.eos),
                "{workload} {name} A"
            );
            assert_eq!(
                (&y.tokens, y.eos),
                (&rb.tokens, rb.eos),
                "{workload} {name} B"
            );
            let steps = x.reused_draft_steps + y.reused_draft_steps;
            if workload == "count" && name == "dynamic" {
                assert!(steps > 0);
            }
            if name != "dynamic" {
                assert_eq!(steps, 0);
            }
            for r in [&x, &y] {
                assert_eq!(
                    r.decode_rows as usize,
                    r.decode_windows
                        .iter()
                        .enumerate()
                        .map(|(i, n)| (i + 1) * n)
                        .sum::<usize>()
                );
                assert!(r.proposed + r.skipped_proposals <= r.draft_calls as usize * (BATCH - 1));
                assert!(r.reused_draft_tokens <= r.proposed);
            }
            if trial > 0 {
                let count = x.tokens.len() + y.tokens.len();
                eprintln!(
                    "windows {}",
                    serde_json::json!({
                        "trial":trial,"workload":workload,"vocab":vocab,"policy":name,
                        "tokens":count,"ms":ms,"tokens_per_second":1000.*count as f64/ms,
                        "shared_steps":x.shared_steps,"calls":x.draft_calls+y.draft_calls,
                        "reused_steps":steps,"reused_tokens":x.reused_draft_tokens+y.reused_draft_tokens,
                        "borrowed_rows":x.borrowed_rows+y.borrowed_rows,
                        "accepted":x.accepted+y.accepted,"proposed":x.proposed+y.proposed,
                        "draft_ms":x.draft_ms+y.draft_ms
                    })
                );
            }
            Ok(())
        };
        // One warm-up, then rotate ordering to balance expert-cache warmth.
        let mut modes = [None, Some(Policy::Fixed), Some(Policy::Dynamic)];
        for trial in 0..=3 {
            for mode in modes {
                run(trial, mode)?;
            }
            modes.rotate_left(1);
        }
    }
    Ok(())
}

#[test]
#[ignore = "local Qwen4 Q2_K and a Vulkan adapter, standard FP32 kernels"]
fn portable_slot_pressure() -> Result<()> {
    let load = |pages, mode| {
        Engine::load_batched(
            Path::new(q::DEFAULT_DIR),
            q::LoadOptions {
                context: q::ContextSize::Fixed(pages * q::context::PAGE),
                slots: q::SlotCount::Fixed(32),
                ..Default::default()
            },
            mode,
        )
    };
    let question = [("user", "What is 19 + 23? Answer with the number.")];
    let ask = |name, limit| Admission {
        expert_kernel: q::ExpertKernel::Standard,
        draft_vocab: q::DraftVocab::Full,
        verify_window: q::VerifyWindow::Full,
        cache_prompt: true,
        ..request(name, &question, 0, limit)
    };
    let names = (0..BATCH).map(|i| format!("chat-{i}")).collect::<Vec<_>>();
    let reference = {
        let mut e = load(1, q::Concurrency::Auto)?.engine;
        e.set_target_policy(q::TargetRows::Auto)?;
        assert!(e.set_target_rows(16).is_err());
        assert_eq!(e.context_plan().running_slots, 1);
        assert_eq!(e.extra_session_bytes(), 0);
        let slot = e.admit(ask(&names[0], 12))?.unwrap();
        assert!(e.admit(ask(&names[1], 12))?.is_none());
        while !e.turn_done(slot) {
            e.tick()?;
        }
        let r = e.finish_turn(slot, false).unwrap();
        let pool = e.pool_stats().unwrap();
        assert_eq!(pool.target_rows, 8);
        assert_eq!(pool.adaptive_rows.unwrap().probes, 0);
        assert!(r.eos);
        assert_eq!(r.output, "42");
        r
    };
    let mut e = load(BATCH, q::Concurrency::Fixed(BATCH))?.engine;
    for (i, name) in names.iter().enumerate() {
        assert_eq!(e.admit(ask(name, 12))?, Some(i));
    }
    while (0..BATCH).any(|i| !e.turn_done(i)) {
        e.tick()?;
    }
    for i in 0..BATCH {
        let r = e.finish_turn(i, false).unwrap();
        assert_eq!(r.tokens, reference.tokens);
        assert!(r.shared_steps > 0 && r.eos);
    }
    assert_eq!(e.pool_stats().unwrap().reserved_pages, [1; BATCH]);
    // A three-page reservation must evict the oldest three histories only.
    let replacement = e.admit(ask("replacement", 130))?.unwrap();
    assert_eq!(replacement, 0);
    assert_eq!(
        e.pool_stats().unwrap().reserved_pages,
        [3, 0, 0, 1, 1, 1, 1, 1]
    );
    e.finish_turn(replacement, true).unwrap();
    let follow = [
        question[0],
        ("assistant", "42"),
        ("user", "Double the answer. Reply with just the number."),
    ];
    let r = isolated(
        &mut e,
        Admission {
            messages: &follow,
            ..ask(&names[BATCH - 1], 12)
        },
    )?;
    assert_eq!(r.cached, reference.prompt_tokens + reference.tokens.len());
    assert_eq!(r.output, "84");
    eprintln!(
        "{} FP32, one-page fallback, eight occupied slots, LRU eviction, cached {} rows in slot 7",
        crate::gpu::Gpu::open().name(),
        r.cached
    );
    Ok(())
}

#[test]
#[ignore = "local Qwen4 Q2_K and a Vulkan adapter, no matrix or FP16 features required"]
fn continuous_portable() -> Result<()> {
    check_portable_kv(q::KvCache::F32, 0)
}

#[test]
#[ignore = "local Qwen4 Q2_K and a Vulkan adapter, no matrix or FP16 features required"]
fn continuous_portable_int8() -> Result<()> {
    check_portable_kv(q::KvCache::Int8, 0)
}

#[test]
#[ignore = "local Qwen4 Q2_K and Vulkan mappable primary buffers"]
fn continuous_portable_host_kv() -> Result<()> {
    check_portable_kv(q::KvCache::Int8, 32)
}

#[test]
#[ignore = "local Qwen4 Q2_K and Vulkan mappable primary buffers"]
fn continuous_int4_host_kv() -> Result<()> {
    check_portable_kv(q::KvCache::Int4, 22)
}

fn check_portable_kv(kv_cache: q::KvCache, kv_host_mib: u32) -> Result<()> {
    let opts = q::LoadOptions {
        kv_cache,
        context: q::ContextSize::Fixed(3073),
        slots: q::SlotCount::Fixed(32),
        ..Default::default()
    };
    let long = format!(
        "{} Count up from 21, separated by commas. Only the list.",
        " gray".repeat(2070)
    );
    let a = [("user", long.as_str())];
    let b = [(
        "user",
        "Write a numbered list of three characteristics of a good teacher.",
    )];
    let baseline = {
        let mut original = Engine::load_for_chat(Path::new(q::DEFAULT_DIR), opts)?.engine;
        original.set_cache_policy(q::CachePolicy::Adaptive);
        [
            original.generate(&a, 16, 0, |_, _| true)?.tokens,
            original.generate(&b, 16, 0, |_, _| true)?.tokens,
        ]
    };
    let mut e = Engine::load_continuous(
        Path::new(q::DEFAULT_DIR),
        q::LoadOptions {
            kv_host_mib,
            ..opts
        },
    )?
    .engine;
    if kv_host_mib > 0 {
        // Force repeated growth on each side of the split.
        e.set_prefill_batch(128)?;
    }
    let portable = |name, msg| Admission {
        expert_kernel: q::ExpertKernel::Standard,
        draft_vocab: q::DraftVocab::Full,
        verify_window: q::VerifyWindow::Full,
        ..request(name, msg, 0, 16)
    };
    let sa = e.admit(portable("a", &a))?.unwrap();
    while e.turn_report(sa).unwrap().tokens.is_empty() {
        e.tick()?;
    }
    let sb = e.admit(portable("b", &b))?.unwrap();
    while !e.turn_done(sa) || !e.turn_done(sb) {
        e.tick()?;
    }
    if kv_host_mib > 0 {
        let p = e.pool_stats().unwrap();
        let plan = e.context_plan();
        let m = p.migration.unwrap();
        assert!(m.sparse_rows > 0 && m.feedback_bytes == 1280 * m.sparse_rows);
        assert!(e.turn_report(sa).unwrap().prompt_tokens > plan.gpu_rows);
        assert_eq!(
            p.gpu_backed_bytes,
            plan.gpu_rows * kv_cache.attention_bytes_per_token()
        );
        assert_eq!(p.gpu_backed_bytes + p.host_backed_bytes, p.backed_bytes);
        assert!(p.host_mapped_pages > 0 && p.host_backed_bytes <= (kv_host_mib as usize) << 20);
        assert_eq!(e.graph.host_kv.len(), q::LAYERS / 4);
        assert_eq!(
            e.graph
                .host_kv
                .values()
                .map(wgpu::Buffer::size)
                .sum::<u64>(),
            p.host_backed_bytes as u64
        );
        eprintln!(
            "GPU rows {}, host pages {}, backed GPU {} host {} bytes",
            plan.gpu_rows, p.host_mapped_pages, p.gpu_backed_bytes, p.host_backed_bytes
        );
    }
    let x = e.finish_turn(sa, false).unwrap();
    let y = e.finish_turn(sb, false).unwrap();
    eprintln!(
        "{} {kv_cache:?}, {} + {} prompt rows, {} shared steps",
        crate::gpu::Gpu::open().name(),
        x.prompt_tokens,
        y.prompt_tokens,
        x.shared_steps
    );
    assert!(x.shared_steps > 0);
    let pool = e.pool_stats().unwrap();
    assert_eq!(
        pool.bytes_per_page,
        pool.page_tokens * kv_cache.attention_bytes_per_token()
    );
    assert_eq!(pool.backed_bytes, 0);
    assert_eq!(pool.host_backed_bytes, 0);
    assert!(e.graph.host_kv.is_empty());
    assert_eq!(x.tokens, baseline[0]);
    assert_eq!(y.tokens, baseline[1]);
    Ok(())
}
#[test]
#[ignore = "requires the pinned Qwen3.6 checkpoint and Vulkan"]
fn compact_expert_batch_accounting() -> Result<()> {
    let mut e = Engine::load_continuous(
        Path::new("artifacts/qwen36-q2k"),
        q::LoadOptions {
            context: q::ContextSize::Fixed(512),
            slots: q::SlotCount::Fixed(64),
            ..Default::default()
        },
    )?
    .engine;
    let primes = [(
        "user",
        "List the first eight prime numbers separated by commas.",
    )];
    let count = [("user", "Count from 1 to 20, separated by commas.")];
    let turn = |messages| Admission {
        expert_kernel: q::ExpertKernel::Standard,
        draft_vocab: q::DraftVocab::Full,
        verify_window: q::VerifyWindow::Full,
        session_id: None,
        ..request("unused", messages, 0, 12)
    };
    let a = e.admit(turn(&primes))?.unwrap();
    while e.turn_report(a).unwrap().tokens.is_empty() {
        e.tick()?;
    }
    let b = e.admit(turn(&count))?.unwrap();
    while !e.turn_done(a) || !e.turn_done(b) {
        e.tick()?;
    }
    let a = e.finish_turn(a, false).unwrap();
    let b = e.finish_turn(b, false).unwrap();
    assert!(a.output.starts_with("2, 3, 5") && b.output.starts_with("1, 2, 3"));
    let widths = e.weights.widths.0;
    let low = *widths.iter().min().unwrap() as u64;
    let high = *widths.iter().max().unwrap() as u64;
    assert!(low < high);
    for r in [a, b] {
        assert!(r.shared_steps > 0 && r.decode_misses > 0);
        assert_eq!(
            r.decode_hits + r.decode_misses,
            r.decode_rows * (q::LAYERS * q::TOP) as u64
        );
        for (misses, bytes) in [
            (r.misses, r.uploaded_bytes),
            (r.decode_misses, r.decode_uploaded_bytes),
        ] {
            assert!((low * misses..=high * misses).contains(&bytes));
            assert!((bytes - low * misses).is_multiple_of(high - low));
        }
    }
    Ok(())
}
