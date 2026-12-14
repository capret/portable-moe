//! Numerical checks and local checkpoint smoke tests for qwen35moe.
use super::{
    ContextPlan, KvCache,
    cache::GATE_BYTES,
    device::*,
    gguf::{
        Checkpoint,
        dense::{Q2, Q3, decode},
    },
    profile::Profiler,
};
use crate::{gpu::Gpu, models::Model};
use anyhow::Result;
use half::f16;

fn graph(format: KvCache) -> DeviceGraph {
    let gpu = Gpu::open();
    DeviceGraph::for_model(
        gpu,
        true,
        format,
        ContextPlan::fixture(gpu, format, 2176),
        false,
        Model::Qwen36,
    )
}

#[test]
#[ignore = "requires Vulkan"]
fn full_attention_keeps_early_and_tail_keys() -> Result<()> {
    for format in [KvCache::F32, KvCache::F16, KvCache::Int8, KvCache::Int4] {
        let mut g = graph(format);
        let mut profiler = Profiler::new(&g.device, &g.queue, false);
        let state = g.attention_storage()?;
        let mut b = Builder {
            graph: &g,
            checkpoint: &Checkpoint::default(),
            state: &state,
            prefix: String::new(),
            ops: vec![],
        };
        b.op("full_attention", 16);
        let row_words = format.target_words(1) / 2;
        let lanes = format.values_per_word();
        let mut kv = vec![0u32; format.target_words(2176)];
        let pack = |v: i32| match format {
            KvCache::F32 => (v as f32).to_bits(),
            KvCache::F16 => u32::from(f16::from_f32(v as f32).to_bits()),
            KvCache::Int8 => v as u32 & 255,
            KvCache::Int4 => v as u32 & 15,
        };
        for t in 0..2176 {
            let page = (t / 64) * 128 * row_words;
            let key = page + t % 64;
            let val = page + (64 + t % 64) * row_words;
            for h in 0..2 {
                let base = h * 256 / lanes;
                kv[key + base * 64] = pack(if t == 0 || t == 2051 { 6 } else { -1 });
                kv[val + base] = pack(if t == 0 {
                    1
                } else if t == 2051 {
                    -2
                } else {
                    0
                });
                if lanes >= 4 {
                    let scale = 512 / lanes + 4 * h;
                    kv[key + scale * 64] = 1f32.to_bits();
                    kv[val + scale] = 1f32.to_bits();
                }
            }
        }
        g.queue.write_buffer(&state, 0, bytemuck::cast_slice(&kv));
        for h in 0..16 {
            g.write(30000 + 512 * h, &[16.]);
        }
        for n in [1, 65, 2051, 2052, 2113] {
            g.write(POSITION, &[(n - 1) as f32]);
            let mut encoder = g.encoder();
            b.ops[0].run(
                &mut encoder.begin_compute_pass(&Default::default()),
                1,
                false,
            );
            let out = g.read(encoder, 43008, STRIDE, 4096, 1, &mut profiler)?;
            // The output gate is sigmoid(0). Both special rows have logit 6.
            let peaks = if n >= 2052 { 2 } else { 1 };
            let expected = 0.5 * if peaks == 2 { -1. } else { 1. }
                / (peaks as f32 + (n - peaks) as f32 * (-7f32).exp());
            for head in out.chunks_exact(256) {
                assert!(
                    (head[0] - expected).abs() < 2e-5,
                    "{format:?} n={n} {} vs {expected}",
                    head[0]
                );
                assert!(head[1..].iter().all(|&v| v == 0.));
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn mixed_down_matches_host() -> Result<()> {
    let g = graph(KvCache::F16);
    let mut profiler = Profiler::new(&g.device, &g.queue, false);
    let mut b = Builder {
        graph: &g,
        checkpoint: &Checkpoint::default(),
        state: &g.dummy,
        prefix: String::new(),
        ops: vec![],
    };
    let input: Vec<f32> = (0..512).map(|i| (i as f32 * 0.23).sin()).collect();
    g.write(60000, &input);
    for width in [Q2, Q3] {
        let slot = 1;
        let stride = 2 * GATE_BYTES + 4096 * width;
        let pool = storage(&g.device, "compact slots", 2 * stride);
        b.ops.clear();
        b.dispatch(
            "expert_down",
            2048,
            Some(&pool),
            [0, 0, (stride / 4) as u32, 0],
        );
        let mut packed: Vec<u8> = (0..width * 4096).map(|i| (i * 71 + i / 29) as u8).collect();
        for block in packed.chunks_exact_mut(width) {
            let i = if width == Q2 { 80 } else { 108 };
            block[i..i + 2].copy_from_slice(&f16::from_f32(0.001).to_le_bytes());
            if width == Q2 {
                block[82..].copy_from_slice(&f16::from_f32(0.002).to_le_bytes());
            }
        }
        let offset = (slot * stride + 2 * GATE_BYTES) as u64;
        g.queue.write_buffer(&pool, offset, &packed);
        g.write(JOBS, &[0., slot as f32, 1.]);
        let mut encoder = g.encoder();
        b.ops[0].run(
            &mut encoder.begin_compute_pass(&Default::default()),
            1,
            false,
        );
        let out = g.read(encoder, 64096, STRIDE, 2048, 1, &mut profiler)?;
        for (&actual, row) in out.iter().zip(packed.chunks_exact(2 * width)) {
            let expected: f32 = input
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let block = &row[i / 256 * width..];
                    x * if width == Q2 {
                        decode::<Q2>(block, i % 256)
                    } else {
                        decode::<Q3>(block, i % 256)
                    }
                })
                .sum();
            assert!(
                (actual - expected).abs() < 2e-5,
                "width {width} {actual} vs {expected}"
            );
        }
    }
    Ok(())
}

fn check_text_model(path: &str, expected: Model) -> Result<()> {
    let mut engine = super::Engine::load(std::path::Path::new(path), super::DEFAULT_SLOTS)?;
    assert_eq!(engine.model(), expected);
    let widths = engine.weights.widths;
    assert_eq!(widths.pool_bytes(&[64; 40]), 2650 << 20);
    for layer in &engine.layers {
        assert_eq!(layer.pool.size(), (layer.cache.stride * 64) as u64);
    }
    assert!(
        engine
            .enable_dflash(std::path::Path::new(super::DRAFT_DIR))
            .is_err()
    );
    let question = [("user", "What is 17 + 25? Answer with just the number.")];
    let prompt = engine.prompt_ids(&question)?;
    assert_eq!(
        prompt,
        [
            248045, 846, 198, 3710, 369, 220, 16, 22, 478, 220, 17, 20, 30, 21134, 440, 1066, 279,
            1324, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271
        ]
    );
    let conversation = [
        ("system", "Be brief."),
        ("user", "One plus one?"),
        ("assistant", "2"),
        ("user", "And twice that?"),
    ];
    let formatted = engine.tokenizer.decode(&engine.prompt_ids(&conversation)?);
    assert_eq!(
        formatted,
        concat!(
            "<|im_start|>system\nBe brief.<|im_end|>\n",
            "<|im_start|>user\nOne plus one?<|im_end|>\n",
            "<|im_start|>assistant\n2<|im_end|>\n",
            "<|im_start|>user\nAnd twice that?<|im_end|>\n",
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    );
    let report = engine.generate(&question, 8, 0, |_, _| true)?;
    let expected_bytes: u64 = engine
        .layers
        .iter()
        .map(|l| l.cache.stride as u64 * l.cache.misses)
        .sum();
    assert_eq!(report.uploaded_bytes, expected_bytes);
    assert_eq!(report.output.trim(), "42");
    assert!(report.eos);
    Ok(())
}

#[test]
#[ignore = "requires the pinned Qwen3.6 Q2_K checkpoint and Vulkan"]
fn qwen36_text() -> Result<()> {
    check_text_model("artifacts/qwen36-q2k", Model::Qwen36)
}

#[test]
#[ignore = "requires the pinned Qwen3.5 Q2_K checkpoint and Vulkan"]
fn qwen35_text() -> Result<()> {
    check_text_model("artifacts/qwen35-q2k", Model::Qwen35)
}
