use super::*;

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2, mappable storage and cooperative matrices"]
fn checkpoint_copy() -> Result<()> {
    let mut e = Engine::load_continuous(
        Path::new(q::DEFAULT_DIR),
        q::LoadOptions {
            context: q::ContextSize::Fixed(8192),
            kv_cache: q::KvCache::F16,
            kv_host_mib: 184,
            slots: q::SlotCount::Fixed(104),
            cache_layout: q::CacheLayout::Profiled,
            prefill_kernel: q::PrefillKernel::F16,
            expert_kernel: q::ExpertKernel::Matrix,
            short_windows: true,
            gpu_layers: q::LAYERS,
            dflash: true,
            ..Default::default()
        },
    )?
    .engine;
    let text = format!(
        "The locker code is 583. Ignore the following filler words.{}\nReturn only the locker code.",
        " test".repeat(2090)
    );
    let prompt = [("user", text.as_str())];
    let mut seed = request("source", &prompt, 7, 12);
    seed.cache_prompt = true;
    let base = isolated(&mut e, seed)?;
    assert_eq!(base.output.trim(), "583");
    let count = base.prompt_tokens + base.tokens.len();
    assert!(count > e.context_plan().gpu_rows);
    let follow = [
        prompt[0],
        ("assistant", base.output.as_str()),
        ("user", "Repeat that code. Answer with digits only."),
    ];
    let next = |id| {
        let mut a = request(id, &follow, 7, 12);
        a.cache_prompt = true;
        a
    };
    let cold = e.admit(next("other"))?.unwrap();
    assert_eq!(e.turn_report(cold).unwrap().cached, 0);
    assert!(e.finish_turn(cold, true).unwrap().cancelled);
    e.set_prefix_sharing(true)?;
    let uncached = e.admit(request("other", &follow, 7, 12))?.unwrap();
    assert_eq!(e.turn_report(uncached).unwrap().cached, 0);
    e.finish_turn(uncached, true);
    let mut changed = follow;
    changed[0] = ("user", "A different first prompt.");
    let mut mismatch = request("other", &changed, 7, 12);
    mismatch.cache_prompt = true;
    let bad = e.admit(mismatch)?.unwrap();
    assert_eq!(e.turn_report(bad).unwrap().cached, 0);
    e.finish_turn(bad, true);
    let dest = e.admit(next("branch"))?.unwrap();
    assert!(e.turn_report(dest).unwrap().cross_session_prefix);
    assert_eq!(e.turn_report(dest).unwrap().cached, count);
    assert!(e.set_prefix_sharing(false).is_err());
    e.tick()?;
    assert!(e.finish_turn(dest, true).unwrap().cancelled);
    let start = Instant::now();
    let copied = isolated(&mut e, next("other"))?;
    let elapsed = start.elapsed().as_secs_f64();
    assert!(copied.cross_session_prefix);
    assert_eq!(copied.cached, count);
    assert_eq!(copied.output.trim(), "583");
    assert_eq!(copied.processed + count, copied.prompt_tokens);
    let original = isolated(&mut e, next("source"))?;
    assert!(!original.cross_session_prefix);
    assert_eq!(original.cached, count);
    assert_eq!(copied.tokens, original.tokens);
    let stats = e.pool_stats().unwrap().prefixes.unwrap();
    assert_eq!(stats.copies, 2);
    assert_eq!(stats.tokens, 2 * count as u64);
    eprintln!(
        "checkpoint {} cached, {} processed, {:.2} ms including copies, {stats:?}",
        count,
        copied.processed,
        elapsed * 1000.
    );
    Ok(())
}
