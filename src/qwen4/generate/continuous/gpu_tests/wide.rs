//! Compare shared verification widths with the same resident weights and inputs.
use super::*;

#[test]
#[ignore = "Qwen4 Q2_K and a Vulkan adapter, no FP16, matrix or DFlash required"]
fn wide_prompt_lookup() -> Result<()> {
    let mut e = Engine::load_batched(
        Path::new(q::DEFAULT_DIR),
        q::LoadOptions {
            context: q::ContextSize::Fixed(2048),
            slots: q::SlotCount::Fixed(32),
            ..Default::default()
        },
        q::Concurrency::Fixed(8),
    )?
    .engine;
    let sequence = (101..=115)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let prompts = (0..8)
        .map(|i| format!("Copy this list exactly, without commentary: {i}, {sequence}"))
        .collect::<Vec<_>>();
    let messages = prompts
        .iter()
        .map(|s| [("user", s.as_str())])
        .collect::<Vec<_>>();
    let names = (0..8).map(|i| format!("lookup-{i}")).collect::<Vec<_>>();
    let req = |i: usize, draft| Admission {
        expert_kernel: q::ExpertKernel::Standard,
        draft_vocab: q::DraftVocab::Full,
        verify_window: q::VerifyWindow::Full,
        ..request(&names[i], &messages[i], draft, 26)
    };
    let mut reference = vec![];
    for i in 0..8 {
        reference.push(isolated(&mut e, req(i, 0))?);
    }
    let mut jobs = (0..8)
        .map(|i| e.admit(req(i, 7)).map(Option::unwrap))
        .collect::<Result<Vec<_>>>()?;
    for width in [32, 32, 24, 17] {
        e.set_target_rows(width)?;
        e.tick()?;
    }
    assert!(e.finish_turn(jobs[3], true).unwrap().cancelled);
    for budget in 9..=16 {
        e.set_target_rows(budget)?;
        e.tick()?;
    }
    jobs[3] = e.admit(req(3, 0))?.unwrap();
    while jobs.iter().any(|&s| !e.turn_done(s)) {
        e.tick()?;
    }
    for (i, slot) in jobs.into_iter().enumerate() {
        let report = e.finish_turn(slot, false).unwrap();
        assert_eq!(report.tokens, reference[i].tokens);
        assert_eq!(report.eos, reference[i].eos);
    }
    let p = e.pool_stats().unwrap();
    assert_eq!(p.peak_rows, 32);
    assert!(p.wide_steps > 0);
    assert_eq!(p.backed_pages, 0);
    eprintln!(
        "{} FP32 prompt lookup: {} wide steps, peak {} rows",
        crate::gpu::Gpu::open().name(),
        p.wide_steps,
        p.peak_rows
    );
    // A full group starts with eight anchor-only passes, then samples
    // prompt lookup. Replacing one slot must discard calibration even when
    // the mask is the same by the time the next decode runs.
    e.set_target_policy(q::TargetRows::Auto)?;
    let mut jobs = (0..8)
        .map(|i| e.admit(req(i, 7)).map(Option::unwrap))
        .collect::<Result<Vec<_>>>()?;
    for _ in 0..13 {
        e.tick()?;
    }
    let tested = e.pool_stats().unwrap();
    let stats = tested.adaptive_rows.unwrap();
    assert_eq!(stats.probes, 1);
    assert!(stats.last_trial.is_some() && tested.wide_steps > p.wide_steps);
    assert!(e.finish_turn(jobs[3], true).unwrap().cancelled);
    let refill = e.admit(req(3, 0))?.unwrap();
    assert_eq!(refill, jobs[3]);
    jobs[3] = refill;
    let reset = e.pool_stats().unwrap();
    assert_eq!(reset.target_rows, 8);
    let stats = reset.adaptive_rows.unwrap();
    assert!(stats.baseline_ms_per_token.is_none() && stats.last_trial.is_some());
    while jobs.iter().any(|&s| !e.turn_done(s)) {
        e.tick()?;
    }
    for (i, slot) in jobs.into_iter().enumerate() {
        let r = e.finish_turn(slot, false).unwrap();
        assert_eq!(r.tokens, reference[i].tokens);
        assert_eq!(r.eos, reference[i].eos);
    }
    assert_eq!(e.pool_stats().unwrap().backed_pages, 0);
    Ok(())
}

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2 and a matrix-capable Vulkan adapter"]
fn wide_verification() -> Result<()> {
    compare_rows(false)
}

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2 and a matrix-capable Vulkan adapter"]
fn adaptive_verification() -> Result<()> {
    compare_rows(true)
}

pub(super) fn prompts(workload: &str) -> [String; BATCH] {
    let topics = [
        "bridges", "railways", "forests", "gardens", "cities", "rivers", "castles", "villages",
    ];
    std::array::from_fn(|i| match workload {
        "count" => {
            let (lo, hi) = (i * 100 + 1, i * 100 + 99);
            format!(
                "List all integers from {lo} to {hi} in ascending order separated by commas. Only the list."
            )
        }
        "prose" => {
            let topic = topics[i];
            format!("Write a short essay on the history of {topic} and their role in society.")
        }
        _ => panic!("unknown comparison workload {workload}"),
    })
}

fn compare_rows(adaptive: bool) -> Result<()> {
    use q::DraftVocab::{Full, Reduced};
    use q::TargetRows::{Auto, Fixed};
    let mut e = accelerated_slots(8)?;
    eprintln!("wide adapter {}", crate::gpu::Gpu::open().name());
    assert!(e.set_target_rows(7).is_err());
    assert!(e.set_target_rows(33).is_err());
    let names = (0..8).map(|i| format!("chat-{i}")).collect::<Vec<_>>();
    for workload in ["count", "prose"] {
        let prompts = prompts(workload);
        let messages = prompts
            .iter()
            .map(|s| [("user", s.as_str())])
            .collect::<Vec<_>>();
        let req = |i: usize, draft, vocab| Admission {
            draft_vocab: vocab,
            ..request(&names[i], &messages[i], draft, 64)
        };
        let mut reference = vec![];
        for i in 0..8 {
            reference.push(isolated(&mut e, req(i, 0, Full))?);
        }
        for (slots, vocab) in [(8, Reduced), (8, Full), (4, Reduced), (2, Reduced)] {
            let mut modes = vec![Fixed(16), Fixed(8)];
            if adaptive {
                modes.push(Auto);
            }
            for trial in 0..=3 {
                for &rows in &modes {
                    e.set_target_policy(rows)?;
                    let before = e.pool_stats().unwrap();
                    let start = Instant::now();
                    let jobs = (0..slots)
                        .map(|i| e.admit(req(i, 7, vocab)).map(Option::unwrap))
                        .collect::<Result<Vec<_>>>()?;
                    while jobs.iter().any(|&s| !e.turn_done(s)) {
                        e.tick()?;
                    }
                    let reports = jobs
                        .iter()
                        .map(|&s| e.finish_turn(s, false).unwrap())
                        .collect::<Vec<_>>();
                    let ms = q::ms(start);
                    let p = e.pool_stats().unwrap();
                    let wide = p.wide_steps - before.wide_steps;
                    let steps = p.shared_steps - before.shared_steps;
                    let tokens = reports.iter().map(|r| r.tokens.len()).sum::<usize>();
                    assert_eq!(p.backed_pages, 0);
                    for (i, r) in reports.iter().enumerate() {
                        assert_eq!(
                            r.tokens, reference[i].tokens,
                            "{workload} {slots} slots {vocab:?} {rows:?} rows job {i}"
                        );
                        assert_eq!(r.eos, reference[i].eos);
                        assert_eq!(
                            r.decode_hits + r.decode_misses,
                            r.decode_rows * (q::TOP * q::LAYERS) as u64
                        );
                        assert!(r.shared_steps > 0);
                    }
                    if rows == Fixed(8) {
                        assert_eq!(wide, 0);
                    }
                    if slots == 8 && rows == Fixed(16) {
                        assert!(wide > 0);
                        assert!(reports.iter().all(|r| r.draft_calls > 0 && r.proposed > 0));
                    }
                    if rows == Auto {
                        let stats = p.adaptive_rows.unwrap();
                        if slots == 8 {
                            assert!(stats.probes > 0);
                            assert!(wide > 0);
                        }
                    }
                    eprintln!(
                        "wide {}",
                        serde_json::json!({
                            "workload":workload,"slots":slots,"vocab":vocab,"rows":rows,"trial":trial,
                            "ms":ms,"tokens":tokens,"tokens_per_second":tokens as f64*1000./ms,
                            "steps":steps,"wide_steps":wide,"shared_rows":p.shared_rows-before.shared_rows,
                            "adaptive":p.adaptive_rows,
                            "draft_calls":reports.iter().map(|r|r.draft_calls).sum::<u64>(),
                            "draft_ms":reports.iter().map(|r|r.draft_ms).sum::<f64>(),
                            "accepted":reports.iter().map(|r|r.accepted).sum::<usize>(),
                            "proposed":reports.iter().map(|r|r.proposed).sum::<usize>(),
                        })
                    );
                }
                modes.rotate_left(1);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2 and a matrix-capable Vulkan adapter"]
fn extended_verification() -> Result<()> {
    // Keep eight private journals, varying only the shared target budget.
    let mut e = Engine::load_batched(
        Path::new(q::DEFAULT_DIR),
        q::LoadOptions {
            context: q::ContextSize::Fixed(2048),
            kv_cache: q::KvCache::F16,
            slots: q::SlotCount::Fixed(104),
            cache_layout: q::CacheLayout::Profiled,
            prefill_kernel: q::PrefillKernel::F16,
            expert_kernel: q::ExpertKernel::Matrix,
            short_windows: true,
            gpu_layers: q::LAYERS,
            dflash: true,
            ..Default::default()
        },
        q::Concurrency::Fixed(8),
    )?
    .engine;
    let prompts = prompts("count");
    let messages = prompts
        .iter()
        .map(|s| [("user", s.as_str())])
        .collect::<Vec<_>>();
    let names = (0..8).map(|i| format!("ext-{i}")).collect::<Vec<_>>();
    let mut reference = None;
    for (trial, budget) in [8, 16, 24, 32, 32, 24, 16, 8].into_iter().enumerate() {
        e.set_target_rows(budget)?;
        let start = Instant::now();
        let jobs = (0..8)
            .map(|i| {
                e.admit(request(&names[i], &messages[i], 7, 48))
                    .map(Option::unwrap)
            })
            .collect::<Result<Vec<_>>>()?;
        while jobs.iter().any(|&i| !e.turn_done(i)) {
            e.tick()?;
        }
        let answers = jobs
            .into_iter()
            .map(|i| e.finish_turn(i, false).unwrap().tokens)
            .collect::<Vec<_>>();
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(e.pool_stats().unwrap().backed_pages, 0);
        assert!(answers.iter().all(|v| v.len() == 48));
        assert!(e.pool_stats().unwrap().peak_rows >= budget);
        if let Some(first) = &reference {
            assert_eq!(&answers, first);
        } else {
            reference = Some(answers);
        }
        eprintln!(
            "extended trial {trial} rows {budget}, {:.2} tok/s",
            384. / seconds
        );
    }
    Ok(())
}
