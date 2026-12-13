use super::*;

#[test]
#[ignore = "Qwen4 Q2_K and Vulkan, standard kernels"]
fn portable_elastic() -> Result<()> {
    let mut e = Engine::load_continuous(
        Path::new(q::DEFAULT_DIR),
        q::LoadOptions {
            context: q::ContextSize::Fixed(4096),
            kv_cache: q::KvCache::F32,
            slots: q::SlotCount::Fixed(32),
            ..Default::default()
        },
    )?
    .engine;
    pressure(&mut e, false)
}

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2 and Vulkan cooperative matrices"]
fn accelerated_elastic() -> Result<()> {
    let mut e = accelerated()?;
    pressure(&mut e, true)?;
    let log = q::bench::log_prompt();
    let prompt = [("user", log.as_str())];
    let mut reference = None;
    let mut routes = vec![];
    // Change policies outside timing. The first request in each group
    // pays to grow the cache. Repeated requests keep those bindings.
    for enabled in [false, true, true, false] {
        e.set_elastic_experts(enabled)?;
        for trial in 0..4 {
            let start = std::time::Instant::now();
            let result = replay_log(&mut e, &prompt, &mut routes)?;
            let elapsed = start.elapsed().as_secs_f64();
            assert!(result.output.contains("119"));
            assert_eq!(result.cached, 0);
            if let Some(tokens) = &reference {
                assert_eq!(&result.tokens, tokens);
            } else {
                reference = Some(result.tokens.clone());
            }
            eprintln!(
                "elastic {}",
                serde_json::json!({"trial":trial,"enabled":enabled,"total_ms":elapsed*1000.0,
                "tokens":result.tokens.len(),"decode":result.decode_per_second,"misses":result.decode_misses,"stats":e.pool_stats().unwrap().elastic})
            );
        }
    }
    Ok(())
}

fn pressure(e: &mut Engine, accelerated: bool) -> Result<()> {
    let a = [(
        "user",
        "Count up from 1 to 200 in order, separated by commas. No explanation.",
    )];
    let b = [(
        "user",
        "List the integers from 501 to 700. Just the numbers.",
    )];
    let make = |id, msg, limit| {
        let mut r = request(id, msg, 0, limit);
        if !accelerated {
            r.expert_kernel = q::ExpertKernel::Standard;
            r.draft_vocab = q::DraftVocab::Full;
            r.verify_window = q::VerifyWindow::Full;
        }
        r
    };
    let base = e.layers.iter().map(|l| l.pool.size()).sum::<u64>();
    let reference = isolated(e, make("a", &a, 48))?;
    assert_eq!(reference.tokens.len(), 48);
    e.set_elastic_experts(true)?;
    let sa = e.admit(make("a", &a, 48))?.unwrap();
    assert!(e.set_elastic_experts(false).is_err());
    for _ in 0..5 {
        e.tick()?;
    }
    let bonus = e.pool_stats().unwrap().elastic.unwrap();
    assert!(bonus.bonus_slots > 0 && bonus.copy_bytes > 0);
    assert_eq!(
        base + bonus.borrowed_bytes as u64,
        e.layers.iter().map(|l| l.pool.size()).sum::<u64>()
    );
    let sb = e
        .admit(make("b", &b, e.context_plan().tokens * 3 / 4))?
        .unwrap();
    e.tick()?;
    let shrunk = e.pool_stats().unwrap().elastic.unwrap();
    assert_eq!(shrunk.bonus_slots, 0);
    assert_eq!(shrunk.contractions, bonus.expansions);
    assert_eq!(base, e.layers.iter().map(|l| l.pool.size()).sum::<u64>());
    assert!(e.finish_turn(sb, true).unwrap().cancelled);
    while !e.turn_done(sa) {
        e.tick()?;
    }
    assert_eq!(e.finish_turn(sa, false).unwrap().tokens, reference.tokens);
    assert_eq!(e.pool_stats().unwrap().backed_pages, 0);
    assert_eq!(isolated(e, make("a", &a, 48))?.tokens, reference.tokens);
    let grown = e.pool_stats().unwrap().elastic.unwrap();
    assert_eq!(grown.bonus_slots, bonus.bonus_slots);
    assert_eq!(grown.expansions, 2 * bonus.expansions);
    eprintln!("pressure {}", serde_json::to_string(&grown)?);
    e.set_elastic_experts(false)?;
    assert!(e.pool_stats().unwrap().elastic.is_none());
    assert_eq!(base, e.layers.iter().map(|l| l.pool.size()).sum::<u64>());
    Ok(())
}
// Capture the first prompt chunk before the next tick overwrites the
// per-layer routing feedback. Report the first changed layer and rank
// rather than relying on a final text mismatch to locate regressions.
fn replay_log(
    e: &mut Engine,
    prompt: &[(&str, &str)],
    routes: &mut Vec<Vec<usize>>,
) -> Result<Report> {
    let slot = e.admit(request("log", prompt, 7, 256))?.unwrap();
    e.tick()?;
    if routes.is_empty() {
        routes.extend(e.layers.iter().map(|l| l.latest.clone()));
    } else {
        for (index, (layer, expected)) in e.layers.iter().zip(&*routes).enumerate() {
            assert_eq!(layer.latest.len(), expected.len(), "prompt layer {index}");
            if let Some(i) = layer.latest.iter().zip(expected).position(|(a, b)| a != b) {
                panic!(
                    "prompt layer {index}, token {}, rank {} selected expert {} instead of {}",
                    i / q::TOP,
                    i % q::TOP,
                    layer.latest[i],
                    expected[i]
                );
            }
        }
    }
    while !e.turn_done(slot) {
        e.tick()?;
    }
    Ok(e.finish_turn(slot, false).unwrap())
}

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2, mappable storage and cooperative matrices"]
fn repeat_log_routing() -> Result<()> {
    compare_prompt_routing(false)
}

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2, mappable storage and cooperative matrices"]
fn interleaved_log_routing() -> Result<()> {
    compare_prompt_routing(true)
}

fn compare_prompt_routing(interleaved: bool) -> Result<()> {
    let mut e = accelerated()?;
    pressure(&mut e, true)?;
    let log = q::bench::log_prompt();
    let prompt = [("user", log.as_str())];
    let mut routes = vec![];
    let mut reference = None;

    use q::PrefillRouting::{Cpu, Gpu};
    for (routing, overlap) in [
        (Gpu, interleaved),
        (Gpu, false),
        (Cpu, false),
        (Gpu, interleaved),
    ] {
        e.set_prefill_routing(routing);
        e.set_transfer_overlap(overlap)?;
        for trial in 0..4 {
            eprintln!("prompt {routing:?} interleaved {} trial {trial}", overlap);
            let result = replay_log(&mut e, &prompt, &mut routes)?;
            assert_eq!(result.interleaved_fills > 0, overlap);
            assert!(result.output.contains("119"));
            assert_eq!(result.cached, 0);
            if let Some(tokens) = &reference {
                assert_eq!(&result.tokens, tokens);
            } else {
                reference = Some(result.tokens);
            }
        }
    }
    Ok(())
}
#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2, mappable storage and cooperative matrices"]
fn resident_overlap() -> Result<()> {
    let log = q::bench::log_prompt();
    let prompt = [("user", log.as_str())];
    let mut routes = vec![];
    let mut tokens = None;
    for layout in [q::CacheLayout::Profiled, q::CacheLayout::Resident] {
        let loaded = Engine::load_batched(
            Path::new(q::DEFAULT_DIR),
            q::LoadOptions {
                kv_cache: q::KvCache::F16,
                slots: q::SlotCount::Fixed(128),
                cache_layout: layout,
                prefill_kernel: q::PrefillKernel::F16,
                expert_kernel: q::ExpertKernel::Matrix,
                short_windows: true,
                gpu_layers: q::LAYERS,
                dflash: true,
                ..Default::default()
            },
            q::Concurrency::Fixed(2),
        )?;
        let pinned = if layout == q::CacheLayout::Resident {
            4
        } else {
            0
        };
        assert_eq!(loaded.cache_plan.resident_layers, pinned);
        assert_eq!(
            loaded.cache_plan.host_bank_bytes,
            ((q::LAYERS - pinned) * q::EXPERTS * q::EXPERT_BYTES) as u64
        );
        assert_eq!(
            loaded.cache_plan.pool_bytes,
            (128 * q::LAYERS * q::EXPERT_BYTES) as u64
        );
        let mut e = loaded.engine;
        if pinned > 0 {
            pressure(&mut e, true)?;
        }
        for overlap in [false, true, true, false] {
            e.set_transfer_overlap(overlap)?;
            let r = replay_log(&mut e, &prompt, &mut routes)?;
            assert_eq!(r.interleaved_fills > 0, overlap);
            assert!(r.output.contains("119"));
            assert_eq!(&r.tokens, tokens.get_or_insert_with(|| r.tokens.clone()));
            for l in e.layers.iter().filter(|l| l.cache.permanent()) {
                assert_eq!(l.router.as_ref().unwrap().backing, e.graph.dummy);
                assert_eq!(l.cache.misses, 0);
                assert!(l.cache.hits > 0);
            }
            eprintln!(
                "{layout:?} overlap {overlap} host {} prefill {:.2} ms decode {:.2} tok/s misses {} mixed {}",
                loaded.cache_plan.host_bank_bytes,
                r.prefill_ms,
                r.decode_per_second,
                r.decode_misses,
                r.interleaved_fills
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2, mappable storage and cooperative matrices"]
fn tiered_routing_replay() -> Result<()> {
    let log = q::bench::log_prompt();
    let prompt = [("user", log.as_str())];
    let mut routes = vec![];
    let mut tokens = None;
    for (layout, routed, pinned) in [
        (q::CacheLayout::Resident, 37, 2),
        (q::CacheLayout::Tiered, 40, 5),
    ] {
        let loaded = Engine::load_batched(
            Path::new(q::DEFAULT_DIR),
            q::LoadOptions {
                context: q::ContextSize::Fixed(2048),
                kv_cache: q::KvCache::F16,
                slots: q::SlotCount::Fixed(104),
                expert_host_mib: Some(11080),
                cache_layout: layout,
                prefill_kernel: q::PrefillKernel::F16,
                expert_kernel: q::ExpertKernel::Matrix,
                short_windows: true,
                gpu_layers: q::LAYERS,
                dflash: true,
                ..Default::default()
            },
            q::Concurrency::Fixed(2),
        )?;
        let plan = loaded.cache_plan;
        assert_eq!(plan.gpu_route_layers, routed);
        assert_eq!(plan.resident_layers, pinned);
        assert_eq!(plan.host_bank_bytes, 35 * q::tiers::BANK);
        assert!(plan.host_bank_bytes + plan.stream_cache_bytes <= 11080 << 20);
        assert_eq!(plan.total_slots, 104 * q::LAYERS);
        let mut e = loaded.engine;
        e.set_transfer_overlap(true)?;
        for _ in 0..2 {
            let r = replay_log(&mut e, &prompt, &mut routes)?;
            assert!(r.output.contains("119") && !r.cancelled);
            assert_eq!(r.cached, 0);
            assert_eq!(&r.tokens, tokens.get_or_insert_with(|| r.tokens.clone()));
            assert_eq!(r.decode_route_readbacks == 0, routed == q::LAYERS);
            assert_eq!(e.cache_runtime().gguf_reads == 0, routed == q::LAYERS);
            eprintln!(
                "{layout:?} pinned {pinned} GPU layers {routed} decode readbacks {} tokens {}",
                r.decode_route_readbacks,
                r.tokens.len()
            );
        }
    }
    Ok(())
}
