//! Compare static and migrating KV on the same loaded engine. Occupy the
//! GPU tier with one retained chat, then reuse it after a longer request.
use super::*;

fn greedy<'a>(
    expert_kernel: q::ExpertKernel,
    id: &'a str,
    messages: &'a [(&'a str, &'a str)],
    limit: usize,
) -> Admission<'a> {
    Admission {
        expert_kernel,
        draft_vocab: q::DraftVocab::Full,
        verify_window: q::VerifyWindow::Full,
        ..request(id, messages, 0, limit)
    }
}

#[test]
#[ignore = "Qwen4 Q2_K, mappable storage and cooperative matrices"]
fn matched_host_migration() -> Result<()> {
    check_migration(
        q::LoadOptions {
            kv_cache: q::KvCache::Int8,
            kv_host_mib: 119,
            context: q::ContextSize::Fixed(8192),
            slots: q::SlotCount::Fixed(112),
            cache_layout: q::CacheLayout::Profiled,
            prefill_kernel: q::PrefillKernel::F16,
            expert_kernel: q::ExpertKernel::Matrix,
            short_windows: true,
            gpu_layers: q::LAYERS,
            ..Default::default()
        },
        &[false, true, true, false, false, true, true, false],
        96,
    )
}

#[test]
#[ignore = "Qwen4 Q2_K and Vulkan mappable primary buffers, no matrix extensions required"]
fn portable_float_migration() -> Result<()> {
    for kv_cache in [q::KvCache::F16, q::KvCache::F32] {
        check_migration(
            q::LoadOptions {
                kv_cache,
                kv_host_mib: (3072 * kv_cache.attention_bytes_per_token()).div_ceil(1 << 20) as u32,
                context: q::ContextSize::Fixed(4096),
                slots: q::SlotCount::Fixed(32),
                expert_kernel: q::ExpertKernel::Standard,
                ..Default::default()
            },
            &[false, true],
            48,
        )?;
    }
    Ok(())
}

fn check_migration(options: q::LoadOptions, trials: &[bool], tokens: usize) -> Result<()> {
    let kernel = options.expert_kernel;
    let format = options.kv_cache;
    let mut engine = Engine::load_continuous(Path::new(q::DEFAULT_DIR), options)?.engine;
    let e = &mut engine;
    assert_eq!(e.context_plan().gpu_rows, 1024);
    let first = format!(
        "The locker code is 583. Ignore the following filler words.{}\nReturn only the locker code.",
        " test".repeat(970)
    );
    let second = format!(
        "{} Count upward from 21 to 200, separated by commas. Only the list.",
        " gray".repeat(2650)
    );
    let a = [("user", first.as_str())];
    let b = [("user", second.as_str())];
    let mut reference = None;
    for (trial, &enabled) in trials.iter().enumerate() {
        e.set_kv_migration(enabled)?;
        let mut seed = greedy(kernel, "idle", &a, 8);
        seed.cache_prompt = true;
        let base = isolated(e, seed)?;
        assert_eq!(base.output.trim(), "583");
        assert_eq!(base.cached, 0);
        let active = isolated(e, greedy(kernel, "hot", &b, tokens))?;
        assert_eq!(active.tokens.len(), tokens);
        let moved = e.pool_stats().unwrap().migration.unwrap_or_default();
        if enabled {
            assert!(moved.promotions > 0 && moved.demotions > 0 && moved.sparse_rows > 0);
            assert_eq!(
                moved.transfer_bytes,
                (moved.promotions + moved.demotions)
                    * 64
                    * format.attention_bytes_per_token() as u64
            );
            assert!(moved.last_gpu_fraction.unwrap() > 0.1, "{moved:?}");
        }
        let follow = [
            a[0],
            ("assistant", base.output.as_str()),
            ("user", "Repeat that code. Answer with digits only."),
        ];
        let mut resume = greedy(kernel, "idle", &follow, 12);
        resume.cache_prompt = true;
        let restored = isolated(e, resume)?;
        assert_eq!(restored.cached, base.prompt_tokens + base.tokens.len());
        assert_eq!(restored.output.trim(), "583");
        let output = (&active.tokens, &restored.tokens);
        if let Some((tokens, answer)) = &reference {
            assert_eq!(output, (tokens, answer));
        } else {
            reference = Some((active.tokens.clone(), restored.tokens.clone()));
        }
        eprintln!(
            "migration {}",
            serde_json::json!({"format":format,"trial":trial, "enabled":enabled,
            "prompt":active.prompt_tokens, "reused":restored.cached, "tokens":active.tokens.len(),
            "tps":active.decode_per_second, "decode_ms":active.decode_ms,"prefill_ms":active.prefill_ms,
            "stats":moved})
        );
        // Evict the retained prefix without running another forward pass.
        let limit = e.context_plan().tokens - e.tokenizer.chat(&a)?.len();
        let slot = e.admit(greedy(kernel, "release", &a, limit))?.unwrap();
        assert!(e.finish_turn(slot, true).unwrap().cancelled);
        assert_eq!(e.pool_stats().unwrap().backed_pages, 0);
    }
    Ok(())
}
