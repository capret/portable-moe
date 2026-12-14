//! Check draft predictions directly as well as final target output. A bad
//! draft can otherwise appear correct because the target rejects its guesses.
use super::*;
use q::DraftVocab::{Full, Reduced};

fn check_proposals(e: &mut Engine, mode: q::DraftHead) -> Result<()> {
    e.set_draft_head(q::DraftHead::Separate)?;
    let mut ids = vec![];
    for i in 0..BATCH {
        let prompt = format!("Keep counting: {}{}", i * 91 + 3, " next".repeat(2 * i));
        let name = format!("test-{i}");
        let req = [("user", prompt.as_str())];
        assert_eq!(e.admit(request(&name, &req, 7, 64))?, Some(i));
    }
    e.tick()?;
    for t in e.turns.iter().flatten() {
        assert!(t.ready());
        ids.push(t.ids.clone());
    }
    // Supply sparse slots in a different order, alternate full and reduced
    // heads, and compare all selector confidences, including rejected tails.
    let slots = [7, 0, 4, 2, 6, 3, 1, 5];
    let mut lists: [Shortlist; BATCH] = std::array::from_fn(|_| Shortlist::default());
    let mut expected = vec![];
    for &slot in &slots {
        e.activate_slot(slot);
        expected.push(e.drafter.as_ref().unwrap().propose(
            &e.graph,
            &e.head,
            &e.weights,
            &ids[slot],
            (slot % 3 != 0).then_some(&mut lists[slot]),
        )?);
    }
    assert_eq!(e.set_draft_head(mode)?, mode);
    let d = e.drafter.as_ref().unwrap();
    let max = d.capacity(&e.graph);
    assert!(max >= 2);
    for n in [2, 3, 5, 8].into_iter().filter(|&n| n <= max) {
        let mut maps: [Shortlist; BATCH] = std::array::from_fn(|_| Shortlist::default());
        let mut inputs = slots[..n]
            .iter()
            .zip(&mut maps)
            .map(|(&slot, list)| q::draft::DraftInput {
                slot,
                committed: &ids[slot],
                shortlist: (slot % 3 != 0).then_some(list),
            })
            .collect::<Vec<_>>();
        let actual = d.propose_batch(&e.graph, &e.head, &e.weights, &mut inputs)?;
        assert_eq!(actual.len(), n);
        for (i, p) in actual.iter().enumerate() {
            assert_eq!(p.ids, expected[i].ids, "batch {n} slot {}", slots[i]);
            for (seen, reference) in p.confidence.into_iter().zip(expected[i].confidence) {
                let delta = (seen - reference).abs();
                if mode == q::DraftHead::Gpu {
                    assert!(
                        delta < 0.0001,
                        "batch {n} slot {} confidence {seen} vs {reference}",
                        slots[i]
                    );
                } else {
                    assert_eq!(delta, 0.);
                }
            }
        }
        eprintln!("matched mixed-vocabulary proposals and selector scores for {n} chats");
    }
    for slot in slots {
        e.finish_turn(slot, true).unwrap();
    }
    assert_eq!(e.pool_stats().unwrap().backed_pages, 0);
    Ok(())
}

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2 and a matrix-capable Vulkan adapter"]
fn draft_head_sweep() -> Result<()> {
    use q::DraftHead::{Gpu, Paired, Separate};
    let mut e = accelerated_slots(BATCH)?;
    eprintln!("draft head adapter {}", crate::gpu::Gpu::open().name());
    for mode in [Paired, Gpu] {
        eprintln!("checking {mode:?}");
        check_proposals(&mut e, mode)?;
    }
    // Keep both tables resident across the three modes, outside timing.
    let names = (0..8).map(|i| format!("score-{i}")).collect::<Vec<_>>();
    for (task, n, rows, vocab) in [
        ("count", 4, 16, Full),
        ("count", 4, 16, Reduced),
        ("prose", 4, 8, Full),
        ("prose", 8, 16, Reduced),
    ] {
        let prompts = wide::prompts(task);
        let messages = prompts
            .iter()
            .map(|p| [("user", p.as_str())])
            .collect::<Vec<_>>();
        let req = |i: usize, draft| Admission {
            draft_vocab: vocab,
            ..request(&names[i], &messages[i], draft, 40)
        };
        e.set_target_rows(rows)?;
        let mut refs = vec![];
        for i in 0..n {
            refs.push(isolated(&mut e, req(i, 0))?);
        }
        let mut modes = [Separate, Paired, Gpu];
        for trial in 0..=3 {
            let mut signature = None;
            for mode in modes {
                e.drafter.as_mut().unwrap().test_scoring(mode);
                let pool = e.graph.pages.as_mut().unwrap();
                pool.shared_steps = trial;
                pool.next_prefill = 0;
                let before = e.pool_stats().unwrap();
                let start = Instant::now();
                let jobs = (0..n)
                    .map(|i| e.admit(req(i, 7)).map(Option::unwrap))
                    .collect::<Result<Vec<_>>>()?;
                while jobs.iter().any(|&s| !e.turn_done(s)) {
                    e.tick()?;
                }
                let reports = jobs
                    .into_iter()
                    .map(|s| e.finish_turn(s, false).unwrap())
                    .collect::<Vec<_>>();
                let ms = q::ms(start);
                let p = e.pool_stats().unwrap();
                assert_eq!(p.backed_pages, 0);
                for (r, reference) in reports.iter().zip(&refs) {
                    assert_eq!(r.tokens, reference.tokens);
                    assert_eq!(r.eos, reference.eos);
                }
                let counts = reports
                    .iter()
                    .map(|r| (r.draft_calls, r.proposed, r.accepted, r.decode_rows))
                    .collect::<Vec<_>>();
                if let Some(prev) = signature.replace(counts.clone()) {
                    assert_eq!(prev, counts);
                }
                let calls = reports.iter().map(|r| r.draft_calls).sum::<u64>();
                let draft_ms = reports.iter().map(|r| r.draft_ms).sum::<f64>();
                let tokens = reports.iter().map(|r| r.tokens.len()).sum::<usize>();
                let pairs = p.draft_head_pairs - before.draft_head_pairs;
                let bytes = p.draft_readback_bytes - before.draft_readback_bytes;
                assert_eq!(pairs > 0, mode != Separate);
                assert_eq!(bytes, calls * if mode == Gpu { 56 } else { 8064 });
                eprintln!(
                    "score {}",
                    serde_json::json!({
                        "task":task,"slots":n,"rows":rows,"vocab":vocab,"mode":mode,"trial":trial,
                        "tokens":tokens,"ms":ms,"tps":tokens as f64*1000./ms,"calls":calls,
                        "pairs":pairs,"bytes":bytes,"draft_ms":draft_ms
                    })
                );
            }
            modes.rotate_left(1);
        }
    }
    Ok(())
}

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2 and a matrix-capable Vulkan adapter"]
fn batched_dflash() -> Result<()> {
    let mut e = accelerated_slots(BATCH)?;
    eprintln!("DFlash adapter {}", crate::gpu::Gpu::open().name());
    check_proposals(&mut e, q::DraftHead::Separate)?;
    let names = (0..BATCH).map(|i| format!("draft-{i}")).collect::<Vec<_>>();
    for task in ["prose", "count"] {
        let prompts = wide::prompts(task);
        let messages = prompts
            .iter()
            .map(|p| [("user", p.as_str())])
            .collect::<Vec<_>>();
        let req = |i: usize, draft, vocab| Admission {
            draft_vocab: vocab,
            ..request(&names[i], &messages[i], draft, 64)
        };
        let mut refs = vec![];
        for i in 0..BATCH {
            refs.push(isolated(&mut e, req(i, 0, Full))?);
        }
        for (slots, rows, vocab) in [
            (8, 16, Reduced),
            (8, 16, Full),
            (4, 16, Reduced),
            (2, 8, Reduced),
            (4, 8, Full),
        ] {
            e.set_target_rows(rows)?;
            for trial in 0..=3 {
                let mut control = None;
                for packed in [trial % 2 == 0, trial % 2 != 0] {
                    // split() uses shared_steps to rotate who receives spare
                    // rows. Replay the same schedule on both sides of a pair.
                    e.set_draft_batching(packed)?;
                    let pool = e.graph.pages.as_mut().unwrap();
                    pool.shared_steps = trial;
                    pool.next_prefill = 0;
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
                    assert_eq!(p.backed_pages, 0);
                    for (i, r) in reports.iter().enumerate() {
                        assert_eq!(r.tokens, refs[i].tokens);
                        assert_eq!(r.eos, refs[i].eos);
                    }
                    let signature = reports
                        .iter()
                        .map(|r| (r.draft_calls, r.proposed, r.accepted, r.decode_rows))
                        .collect::<Vec<_>>();
                    if let Some(prior) = control.replace(signature.clone()) {
                        assert_eq!(prior, signature);
                    }
                    let tokens = reports.iter().map(|r| r.tokens.len()).sum::<usize>();
                    let calls = reports.iter().map(|r| r.draft_calls).sum::<u64>();
                    let draft_ms = reports.iter().map(|r| r.draft_ms).sum::<f64>();
                    let batches = p.draft_batches - before.draft_batches;
                    let batched = p.batched_drafts - before.batched_drafts;
                    assert_eq!(batches > 0, packed);
                    assert_eq!(
                        batched,
                        reports.iter().map(|r| r.batched_draft_calls).sum::<u64>()
                    );
                    assert!(batched >= 2 * batches && batched <= calls);
                    eprintln!(
                        "draft_batch {}",
                        serde_json::json!({
                            "task":task,"slots":slots,"rows":rows,"vocab":vocab,"trial":trial,
                            "packed":packed,"tokens":tokens,"ms":ms,"tps":tokens as f64*1000./ms,
                            "draft_ms":draft_ms,"calls":calls,"batches":batches,"batched":batched,
                            "readbacks":calls-batched+batches,
                        })
                    );
                }
            }
        }
    }
    Ok(())
}
