//! Independent CPU checks of pooling, ranking, causal row selection and
//! target attention. These fixtures need Vulkan but no model checkpoint.
use super::{CONTEXT, KvCache, device::*, gguf::Checkpoint, profile::Profiler};
use anyhow::Result;
use std::cmp::Reverse;

const IQ: usize = 39216;
const LIST: usize = 48000;
const QKV: usize = 30000;

#[test]
#[ignore = "requires a Vulkan GPU"]
fn draft_sliding_window() -> Result<()> {
    for format in [KvCache::F32, KvCache::F16, KvCache::Int8, KvCache::Int4] {
        check_draft_ring(format)?;
    }
    Ok(())
}

fn quantize(format: KvCache, value: f32) -> f32 {
    match format {
        KvCache::F32 => value,
        KvCache::Int8 => (value * 127.).round() / 127.,
        KvCache::Int4 => (value * 7.).round() / 7.,
        KvCache::F16 => half::f16::from_f32(value).to_f32(),
    }
}

fn check_draft_ring(format: KvCache) -> Result<()> {
    use super::draft::{KV_ROWS, WINDOW};
    let graph = DeviceGraph::with_kv(crate::gpu::Gpu::open(), false, format);
    let checkpoint = Checkpoint::default();
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let format = format.draft_format();
    let state = storage(&graph.device, "draft ring", format.draft_bytes());
    let norm = graph.upload("draft scale", bytemuck::cast_slice(&[1f32; 128]));
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &state,
        prefix: String::new(),
        ops: vec![],
    };
    b.dispatch("draft_rope", 2, Some(&norm), [20000, 0, 0, 0]);
    b.op("draft_attention", 16);
    for pos in [WINDOW - 3, KV_ROWS - 1, 2 * KV_ROWS + 3, CONTEXT - BATCH] {
        // Zero queries give the rolling mean of the stored positions.
        // A full speculative write must leave the first row's window intact.
        let stride = 512 / format.values_per_word();
        let mut initial = vec![0u32; KV_ROWS * stride];
        for t in pos.saturating_sub(WINDOW)..pos {
            let base = t % KV_ROWS * stride + stride / 2;
            let pair = match format {
                KvCache::Int8 | KvCache::Int4 => unreachable!(),
                KvCache::F32 => (t as f32).to_bits(),
                KvCache::F16 => u32::from(half::f16::from_f32(t as f32).to_bits()) * 0x10001,
            };
            initial[base..base + stride / 2].fill(pair);
        }
        graph
            .queue
            .write_buffer(&state, 0, bytemuck::cast_slice(&initial));
        for row in 0..BATCH {
            graph.write(row * STRIDE + POSITION, &[(pos + row) as f32]);
            graph.write(row * STRIDE + 17000, &[0.; 2048]);
            graph.write(row * STRIDE + 20000, &[0.; 256]);
            graph.write(row * STRIDE + 20256, &[(pos + row) as f32; 256]);
        }
        let mut encoder = graph.encoder();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for op in &b.ops {
                op.run(&mut pass, BATCH, false);
            }
        }
        let results = graph.read(encoder, 22000, STRIDE, 2048, BATCH, &mut profiler)?;
        for (row, values) in results.chunks_exact(2048).enumerate() {
            let last = pos + row;
            let start = (last + 1).saturating_sub(WINDOW);
            let expected = (start..=last)
                .map(|t| quantize(format, t as f32))
                .sum::<f32>()
                / (last + 1 - start) as f32;
            assert!(
                values.iter().all(|&v| (v - expected).abs() < 0.001),
                "last {last} expected {expected} got {}",
                values[0]
            );
        }
    }
    Ok(())
}

fn signal(i: usize) -> f32 {
    let z = (i as u32).wrapping_mul(2654435761);
    ((z ^ (z >> 11)).wrapping_mul(2246822519) >> 9) as f32 / 4194304. - 1.
}

fn normalized(mut v: [f32; 128], pos: usize, scale: &[f32]) -> [f32; 128] {
    let rms = (v.iter().map(|x| x * x).sum::<f32>() / 128. + 1e-6).sqrt();
    for (x, w) in v.iter_mut().zip(scale) {
        *x *= w / rms;
    }
    for i in 0..32 {
        let angle = (pos as f32) * 1e7_f32.powf(-(i as f32) / 32.);
        let (s, c) = angle.sin_cos();
        (v[i], v[i + 32]) = (c * v[i] - s * v[i + 32], s * v[i] + c * v[i + 32]);
    }
    v
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn sparse_attention_reference() -> Result<()> {
    for format in [KvCache::F32, KvCache::F16, KvCache::Int8, KvCache::Int4] {
        check_sparse_attention(format, CONTEXT)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan with at least 128 MiB storage bindings"]
fn sparse_attention_beyond_32k() -> Result<()> {
    check_sparse_attention(KvCache::F16, 33_011)?;
    check_sparse_attention(KvCache::Int8, 33_011)
}

// Only the selector and scratch are needed. No large KV allocation or
// checkpoint is involved. The last workgroup lanes see >65,535 prior ties.
#[test]
#[ignore = "requires Vulkan with 800 MiB storage bindings"]
fn sparse_attention_long_ties() -> Result<()> {
    let gpu = crate::gpu::Gpu::open();
    let tokens = 270_336;
    let plan = super::ContextPlan::fixture(gpu, KvCache::F16, tokens);
    let layout = super::context::Scratch::new(tokens, super::context::binding_bytes(gpu), 0);
    let graph = DeviceGraph::configured(gpu, false, KvCache::F16, plan, false);
    let checkpoint = Checkpoint::default();
    let state = storage(&graph.device, "selector placeholder", 4);
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &state,
        prefix: String::new(),
        ops: vec![],
    };
    b.op("qsa_select", 1);
    for row in 0..2 {
        graph.write(row * STRIDE + POSITION, &[(tokens - 1) as f32]);
        let mut scores = vec![0.; tokens / 4];
        if row == 1 {
            scores[tokens / 4 - 1] = 1.;
        }
        graph.write(layout.score_base + row * layout.score_stride, &scores);
    }
    let mut encoder = graph.encoder();
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        b.ops[0].run(&mut pass, 2, false);
    }
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let selected = graph.read(encoder, LIST, STRIDE, 512, 2, &mut profiler)?;
    for (i, &actual) in selected.iter().enumerate() {
        let expected = if i == 1023 { tokens / 4 - 1 } else { i % 512 };
        assert_eq!(actual, expected as f32, "index {i}");
    }
    Ok(())
}

fn check_sparse_attention(format: KvCache, tokens: usize) -> Result<()> {
    sparse_reference(format, tokens, false)
}

#[test]
#[ignore = "requires Vulkan mappable primary buffers"]
fn sparse_attention_host_tail() -> Result<()> {
    for format in [KvCache::F32, KvCache::F16, KvCache::Int8, KvCache::Int4] {
        sparse_reference(format, 4163, true)?;
    }
    Ok(())
}

fn sparse_reference(format: KvCache, tokens: usize, host: bool) -> Result<()> {
    let gpu = crate::gpu::Gpu::open();
    let mut plan = super::ContextPlan::fixture(gpu, format, tokens);
    if host {
        plan.gpu_rows = 2048;
        plan.host_attention_bytes =
            ((plan.rows - plan.gpu_rows) * format.attention_bytes_per_token()) as u64;
    }
    let layout = super::context::Scratch::new(plan.rows, super::context::binding_bytes(gpu), 0);
    let mut graph = DeviceGraph::configured(gpu, false, format, plan, false);
    let checkpoint = Checkpoint::default();
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let state = graph.attention_storage()?;
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &state,
        prefix: String::new(),
        ops: vec![],
    };
    let scale = (0..128).map(|i| 1. + signal(i) * 0.3).collect::<Vec<_>>();
    let norm = graph.upload("indexer scale", bytemuck::cast_slice(&scale));
    b.dispatch("qsa_store", 2, None, [IQ as u32, 0, 0, 0]);
    b.dispatch("qsa_pool", 1, Some(&norm), [0; 4]);
    b.dispatch("qsa_query", 4, Some(&norm), [IQ as u32, 0, 0, 0]);
    b.dispatch(
        "qsa_score",
        plan.rows.div_ceil(256),
        None,
        [IQ as u32, 0, 0, 0],
    );
    b.op("qsa_select", 1);
    b.op("attention_scores", 16 * 33);
    b.op("attention_values", format.value_groups());
    let raw = (0..128 * tokens).map(signal).collect::<Vec<_>>();
    let page_words = if host {
        format.attention_bytes(64) / 4
    } else {
        format.target_words(64)
    };
    let mut kv = vec![0u32; page_words * (plan.rows / 64)];
    let word = |value: f32| match format {
        KvCache::F32 => value.to_bits(),
        KvCache::Int8 => u32::from((value * 127.).round() as i8 as u8),
        KvCache::Int4 => u32::from((value * 7.).round() as i8 as u8) & 15,
        KvCache::F16 => u32::from(half::f16::from_f32(value).to_bits()),
    };
    for row in 0..tokens {
        let page = row / 64 * page_words;
        let key = page + row % 64;
        let value = page + (64 + row % 64) * (format.target_words(1) / 2);
        kv[key] = word(signal(row + 131));
        kv[value] = word(signal(row + 273));
        if format == KvCache::F16 {
            for i in 128..256 {
                let pair = word(signal(row + i)) | (word(signal(row + i + 73)) << 16);
                kv[key + i * 64] = pair;
                kv[value + i] = pair.rotate_left(16);
            }
        }
        if matches!(format, KvCache::Int8 | KvCache::Int4) {
            let offset = 512 / format.values_per_word();
            let scale = if format == KvCache::Int4 {
                1f32 / 7.
            } else {
                1f32 / 127.
            };
            kv[key + offset * 64] = scale.to_bits();
            kv[value + offset] = scale.to_bits();
            if format == KvCache::Int8 {
                // Exercise every scale and packed lane in the second KV head.
                for i in 64..128 {
                    let bytes = (i as u32).wrapping_mul(0x85eb_ca6b) ^ row as u32;
                    kv[key + i * 64] = bytes;
                    kv[value + i] = bytes.rotate_left(8);
                }
                for i in 4..8 {
                    let s = (scale * (i as f32 * 0.125)).to_bits();
                    kv[key + (offset + i) * 64] = s;
                    kv[value + offset + i] = s;
                }
            }
        }
    }
    let (local, overflow) = kv.split_at(plan.gpu_rows / 64 * page_words);
    graph
        .queue
        .write_buffer(&state, 0, bytemuck::cast_slice(local));
    if host {
        let tail = &graph.host_kv[&state];
        assert!(tail.usage().contains(wgpu::BufferUsages::MAP_READ));
        graph
            .queue
            .write_buffer(tail, 0, bytemuck::cast_slice(overflow));
    }
    let pooled = raw
        .chunks_exact(512)
        .enumerate()
        .map(|(i, group)| {
            normalized(
                std::array::from_fn(|c| (0..4).map(|r| group[r * 128 + c]).sum::<f32>() / 4.),
                i * 4,
                &scale,
            )
        })
        .collect::<Vec<_>>();
    // Split through pools at three different offsets.
    for start in (0..tokens).step_by(127) {
        let n = 127.min(tokens - start);
        let mut encoder = graph.encoder();
        for r in 0..n {
            let pos = start + r;
            graph.write(r * STRIDE + POSITION, &[pos as f32]);
            graph.write(r * STRIDE + IQ, &raw[pos * 128..pos * 128 + 128]);
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for op in &b.ops[..2] {
                op.run(&mut pass, n, false);
            }
        }
        graph.queue.submit([encoder.finish()]);
    }
    let counts = [
        2048,
        2049,
        2050,
        2051,
        2052,
        2053,
        4095,
        4096,
        tokens - 2,
        tokens - 1,
        tokens,
        tokens,
    ];
    let n = counts.len();
    let mut queries = vec![];
    for (r, count) in counts.into_iter().enumerate() {
        let q: Vec<_> = (0..512)
            .map(|i| {
                if r == n - 1 {
                    0.
                } else {
                    signal(i + r * 512 + 17)
                }
            })
            .collect();
        graph.write(r * STRIDE + POSITION, &[(count - 1) as f32]);
        graph.write(r * STRIDE + IQ, &q);
        graph.write(r * STRIDE + QKV, &[16.]);
        graph.write(r * STRIDE + QKV + 1, &[0.; 8191]);
        if matches!(format, KvCache::F16 | KvCache::Int8) {
            for head in 8..16 {
                let values = (0..512)
                    .map(|i| signal(i + head * 117 + r))
                    .collect::<Vec<_>>();
                graph.write(r * STRIDE + QKV + head * 512, &values);
            }
        }
        queries.push(q);
    }
    let mut encoder = graph.encoder();
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for op in &b.ops[2..5] {
            op.run(&mut pass, n, false);
        }
    }
    let selected = graph.read(encoder, LIST, STRIDE, 512, n, &mut profiler)?;
    let scores = graph.read(
        graph.encoder(),
        layout.score_base,
        layout.score_stride,
        plan.rows / 4,
        n,
        &mut profiler,
    )?;
    let mut encoder = graph.encoder();
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for op in &b.ops[5..] {
            op.run(&mut pass, n, false);
        }
    }
    let y = graph.read(encoder, 43008, STRIDE, 1, n, &mut profiler)?;
    if matches!(format, KvCache::F16 | KvCache::Int8) {
        let multi = graph.read(graph.encoder(), 43008, STRIDE, 4096, n, &mut profiler)?;
        // Compare every channel, including partially visible final pools.
        let mut ungrouped = b.ops[5..].to_vec();
        for op in &mut ungrouped {
            op.single_head();
        }
        let mut encoder = graph.encoder();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for op in &ungrouped {
                op.run(&mut pass, n, false);
            }
        }
        let single = graph.read(encoder, 43008, STRIDE, 4096, n, &mut profiler)?;
        assert!(multi[2048..].iter().any(|v| v.abs() > 1e-5));
        for (i, (&a, &b)) in multi.iter().zip(&single).enumerate() {
            // The softmax and dequantization may contract into a single FMA.
            assert!((a - b).abs() < 1e-6, "channel {i} grouped {a} single {b}");
        }
    }
    for (r, count) in counts.into_iter().enumerate() {
        let mut groups: Vec<_> = (0..count / 4).collect();
        if groups.len() > 512 {
            let heads = queries[r]
                .chunks_exact(128)
                .map(|q| normalized(q.try_into().unwrap(), count - 1, &scale))
                .collect::<Vec<_>>();
            let gpu = &scores[r * (plan.rows / 4)..][..groups.len()];
            for (i, &actual) in gpu.iter().enumerate() {
                let expected: f32 = heads
                    .iter()
                    .map(|q| {
                        q.iter()
                            .zip(&pooled[i])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            .max(0.)
                    })
                    .sum();
                assert!(
                    (actual - expected).abs() < 0.04,
                    "count {count} group {i} score {actual} expected {expected}"
                );
            }
            // Sort the measured logits to isolate rank/tie handling from
            // small platform differences in sine and cosine.
            groups.sort_by_key(|&i| Reverse(gpu[i].to_bits()));
            groups.truncate(512);
            groups.sort_unstable();
            for (j, &group) in groups.iter().enumerate() {
                assert_eq!(
                    selected[r * 512 + j],
                    group as f32,
                    "count {count} slot {j}"
                );
            }
        }
        let mut total = 0.;
        let mut value = 0.;
        for t in groups
            .into_iter()
            .flat_map(|i| 4 * i..4 * i + 4)
            .chain(count / 4 * 4..count)
        {
            let weight = quantize(format, signal(t + 131)).exp();
            total += weight;
            value += weight * quantize(format, signal(t + 273));
        }
        let expected = 0.5 * value / total;
        assert!(
            (y[r] - expected).abs() < 1e-6,
            "count {count} {} expected {expected}",
            y[r]
        );
    }
    Ok(())
}

// The query path only needs one row of scratch. Exercise large absolute
// positions without allocating a million-token KV cache.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn target_rope_positions() -> Result<()> {
    let graph = DeviceGraph::new(crate::gpu::Gpu::open());
    let checkpoint = Checkpoint::default();
    let scale = graph.upload("unit RoPE scale", bytemuck::cast_slice(&[1.0f32; 256]));
    let state = storage(&graph.device, "unused", 4);
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &state,
        prefix: String::new(),
        ops: vec![],
    };
    b.dispatch("rope", 1, Some(&scale), [QKV as u32, 0, 512, 0]);
    let positions = [0, 31, 2047, 33_010, 102_383, 204_779, 1_000_000];
    for (i, &pos) in positions.iter().enumerate() {
        graph.write(i * STRIDE + POSITION, &[pos as f32]);
        graph.write(i * STRIDE + QKV, &[1.; 256]);
    }
    let mut encoder = graph.encoder();
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        b.ops[0].run(&mut pass, positions.len(), false);
    }
    let mut p = Profiler::new(&graph.device, &graph.queue, false);
    let data = graph.read(encoder, QKV, STRIDE, 64, positions.len(), &mut p)?;
    let rms = (1.0f32 + 1e-6).sqrt();
    for (row, pos) in data.chunks_exact(64).zip(positions) {
        for j in 0..32 {
            let theta = pos as f32 * (1e7_f64.powf(-(j as f64) / 32.) as f32);
            let (sn, cs) = theta.sin_cos();
            for (k, want) in [(j, (cs - sn) / rms), (j + 32, (cs + sn) / rms)] {
                assert!(
                    (row[k] - want).abs() < 3e-5,
                    "position {pos} channel {k}: {} expected {want}",
                    row[k]
                );
            }
        }
    }
    Ok(())
}
