//! Replay the 25K lookup with a single model load. The host and GPU expert
//! caches remain warm, but no request is allowed to reuse a prompt prefix.
use anyhow::{Result, ensure};
use portable_moe::qwen4::{
    CacheLayout, CachePolicy, ContextSize, DEFAULT_DIR, DraftVocab, Engine, ExpertKernel, KvCache,
    LoadOptions, PrefillKernel, SlotCount, VerifyWindow,
};
use std::{env, fs, path::Path};

#[test]
#[ignore = "requires Qwen4, DFlash 2, Vulkan matrices and MOE_25K_MESSAGES from bench_cold.py"]
fn replay_expert_transfers() -> Result<()> {
    let messages: serde_json::Value =
        serde_json::from_slice(&fs::read(env::var("MOE_25K_MESSAGES")?)?)?;
    let prompt = messages[0]["content"]
        .as_str()
        .filter(|s| s.contains("Find the code for key 01062."))
        .expect("use the standard middle-row 25K lookup");
    let mut engine = Engine::load_configured(
        Path::new(DEFAULT_DIR),
        LoadOptions {
            context: ContextSize::Fixed(26368),
            kv_cache: KvCache::F16,
            slots: SlotCount::Fixed(80),
            cache_layout: CacheLayout::Tiered,
            gpu_layers: 40,
            expert_host_mib: Some(4096),
            short_windows: true,
            prefill_kernel: PrefillKernel::Matrix,
            expert_kernel: ExpertKernel::Matrix,
            dflash: true,
            ..Default::default()
        },
    )?
    .engine;
    engine.set_transfer_overlap(true)?;
    engine.set_cache_policy(CachePolicy::Adaptive);
    engine.set_draft_vocab(DraftVocab::Reduced)?;
    engine.set_verify_window(VerifyWindow::Adaptive)?;
    engine.set_host_profiling();

    // Start with drafting enabled, then reverse the order in the second pair.
    let mut reference = None;
    for (round, draft) in [7, 0, 7, 7, 0].into_iter().enumerate() {
        let r = engine.generate(&[("user", prompt)], 256, draft, |_, _| true)?;
        ensure!(!r.cancelled && r.cached == 0 && r.prompt_tokens == 25584);
        ensure!(r.neural_draft == (draft > 0));
        ensure!(
            r.output
                .chars()
                .take(80)
                .collect::<String>()
                .contains("10115")
        );
        let p = &r.profile.as_ref().unwrap().prefill;
        let same = &r.tokens == reference.get_or_insert_with(|| r.tokens.clone());
        eprintln!(
            "round={round} draft={draft} prefill_ms={:.1} staging_ms={:.1} embedding_ms={:.1} copies={} bytes={} decode_tps={:.2} tokens={} same_as_first={same}",
            r.prefill_ms,
            p.staging_ms,
            p.embedding_ms,
            p.upload_calls,
            p.uploaded_bytes,
            r.decode_per_second,
            r.tokens.len()
        );
    }
    Ok(())
}
