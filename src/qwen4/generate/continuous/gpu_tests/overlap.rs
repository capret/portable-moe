//! Alternate fill scheduling on the same banks, model and cache budget.
use super::*;

#[test]
#[ignore = "Qwen4 Q2_K, DFlash 2, mappable storage and cooperative matrices"]
fn direct_overlap() -> Result<()> {
    let mut e = Engine::load_continuous(
        Path::new(q::DEFAULT_DIR),
        q::LoadOptions {
            context: q::ContextSize::Fixed(4096),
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
    )?
    .engine;
    let prompt = [(
        "user",
        "Count upward from 21 to 200, separated by commas. Only the list.",
    )];
    let mut reference = None;
    for draft in [0, 7] {
        for (trial, enabled) in [
            false, true, true, false, false, true, true, false, false, true,
        ]
        .into_iter()
        .enumerate()
        {
            e.graph.overlap_decode = enabled;
            let result = isolated(&mut e, request("count", &prompt, draft, 96))?;
            assert_eq!(result.tokens.len(), 96);
            assert_eq!(result.cached, 0);
            assert!(result.decode_misses > 0);
            if let Some(tokens) = &reference {
                assert_eq!(&result.tokens, tokens);
            } else {
                reference = Some(result.tokens.clone());
            }
            eprintln!(
                "overlap {}",
                serde_json::json!({"trial":trial,"enabled":enabled,"draft":draft,
               "tokens":result.tokens.len(),"decode":result.decode_per_second,"misses":result.decode_misses,
               "accepted":result.accepted, "decode_ms":result.decode_ms})
            );
        }
    }
    Ok(())
}
