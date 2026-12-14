//! Small deterministic Vulkan fixtures for the attention and recurrent kernels.
use super::{
    device::*,
    gguf::Checkpoint,
    profile::{Profiler, Stage},
};
use anyhow::Result;
use wgpu::Buffer;
const ATTN: usize = 43008;
const QKV: usize = 30000;
const BA: usize = 42288;
const SIZE: usize = super::layer::LIVE_WORDS;

fn values(len: usize) -> Vec<f32> {
    let mut seed = 12345678u32;
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / 16777216. - 0.5) * 0.25
        })
        .collect()
}

fn compare(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    let mut count = 0;
    let mut max = 0f32;
    for (a, b) in a.iter().zip(b) {
        assert!(a.is_finite() && b.is_finite());
        if a.to_bits() != b.to_bits() {
            count += 1;
            max = max.max((a - b).abs());
        }
    }
    if count > 0 {
        eprintln!("  {count} mismatches, max abs {max}");
    }
    count
}

#[test]
#[ignore = "requires Vulkan"]
fn tiled_conv_matches_serial() -> Result<()> {
    let graph = DeviceGraph::new(crate::gpu::Gpu::open());
    let checkpoint = Checkpoint::default();
    let state = storage(&graph.device, "tile histories", 98304 * 4);
    let initial = values(98304);
    let weights = graph.upload("test conv", bytemuck::cast_slice(&values(8192 * 4)));
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &state,
        prefix: String::new(),
        ops: vec![],
    };
    b.dispatch("conv", 128, Some(&weights), [0; 4]);
    let mut timer = Profiler::new(&graph.device, &graph.queue, true);
    let inputs = values(graph.prefill_limit * 8192);
    for n in [64, 65, 79, 128, 614, 768]
        .into_iter()
        .filter(|&n| n <= graph.prefill_limit)
    {
        let mut trial = |tiled| -> Result<Vec<f32>> {
            graph.write(BATCH_INFO, &[n as f32, 0.]);
            graph
                .queue
                .write_buffer(&state, 0, bytemuck::cast_slice(&initial));
            for (t, row) in inputs.chunks_exact(8192).take(n).enumerate() {
                graph.write(t * STRIDE + QKV, row);
            }
            timer.begin();
            let mut enc = graph.encoder();
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    timestamp_writes: timer.timestamps(Stage::Recurrent),
                    ..Default::default()
                });
                b.ops[0].run(&mut pass, n, tiled);
            }
            let mut output = vec![];
            for row in (0..n).step_by(128) {
                output.extend(graph.read(
                    enc,
                    row * STRIDE + QKV,
                    STRIDE,
                    8192,
                    (n - row).min(128),
                    &mut timer,
                )?);
                enc = graph.encoder();
            }
            enc.copy_buffer_to_buffer(
                &state,
                0,
                &graph.scratch,
                (graph.logits * 4) as u64,
                state.size(),
            );
            output.extend(graph.read(enc, graph.logits, 1, initial.len(), 1, &mut timer)?);
            if let Some(g) = timer.stats.gpu.as_ref() {
                eprintln!("conv n={n} tiled={tiled} {:.1} us", g.recurrent_ms * 1000.);
            }
            Ok(output)
        };
        assert_eq!(compare(&trial(false)?, &trial(true)?), 0, "conv n={n}");
    }
    Ok(())
}

#[test]
#[ignore = "isolated convolution and L2 benchmark, requires Vulkan timestamps"]
fn compare_conv_l2() -> Result<()> {
    let gpu = crate::gpu::Gpu::open();
    eprintln!("adapter {}", gpu.name());
    let graph = DeviceGraph::new(gpu);
    let checkpoint = Checkpoint::default();
    let state = storage(&graph.device, "test histories", 98304 * 4);
    let history = values(98304);
    let weights = graph.upload("test conv", bytemuck::cast_slice(&values(8192 * 4)));
    let mut profiler = Profiler::new(&graph.device, &graph.queue, true);
    anyhow::ensure!(profiler.has_gpu_timers(), "need GPU timestamps");
    for n in [1, 4, 8, 32, 128] {
        if n > graph.prefill_limit {
            continue;
        }
        let mut b = Builder {
            graph: &graph,
            checkpoint: &checkpoint,
            state: &state,
            prefix: String::new(),
            ops: vec![],
        };
        b.dispatch("conv", 128, Some(&weights), [0; 4]);
        b.op("l2_norm", 32);
        b.dispatch("probe_conv_l2", 64, Some(&weights), [n as u32, 0, 0, 0]);
        b.dispatch(
            "probe_conv_registers",
            64,
            Some(&weights),
            [n as u32, 0, 0, 0],
        );
        b.dispatch("probe_conv_local", 128, Some(&weights), [0; 4]);
        b.op("l2_norm", 32);
        let inputs = values(n * 8192);
        let mut run = |ops: &[Dispatch], repeats: usize| -> Result<(Vec<f32>, f64)> {
            profiler.begin();
            graph.write(BATCH_INFO, &[n as f32, 0.]);
            graph
                .queue
                .write_buffer(&state, 0, bytemuck::cast_slice(&history));
            for (t, row) in inputs.chunks_exact(8192).enumerate() {
                graph.write(t * STRIDE + QKV, row);
            }
            let mut enc = graph.encoder();
            for _ in 0..repeats {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    timestamp_writes: profiler.timestamps(Stage::Recurrent),
                    ..Default::default()
                });
                for op in ops {
                    op.run(&mut pass, n, false);
                }
            }
            if repeats == 1 {
                let mut out = graph.read(enc, QKV, STRIDE, 8192, n, &mut profiler)?;
                let mut enc = graph.encoder();
                enc.copy_buffer_to_buffer(
                    &state,
                    0,
                    &graph.scratch,
                    (graph.logits * 4) as u64,
                    state.size(),
                );
                out.extend(graph.read(enc, graph.logits, 1, history.len(), 1, &mut profiler)?);
                return Ok((out, 0.));
            }
            graph.read(enc, QKV, 1, 1, 1, &mut profiler)?;
            let us = profiler.stats.gpu.as_ref().unwrap().recurrent_ms * 1000. / repeats as f64;
            Ok((vec![], us))
        };
        let plans = [&b.ops[..2], &b.ops[2..3], &b.ops[3..4], &b.ops[4..]];
        let control = run(plans[0], 1)?.0;
        for plan in &plans[1..] {
            assert_eq!(
                compare(&control, &run(plan, 1)?.0),
                0,
                "{} n={n}",
                plan[0].name
            );
        }
        let mut times = plans.map(|_| vec![]);
        for round in 0..16 {
            for offset in 0..plans.len() {
                let i = (round + offset) % plans.len();
                let us = run(plans[i], 64)?.1;
                if round >= 4 {
                    times[i].push(us);
                }
            }
        }
        let [base, fused, combined, local] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            (t[5] + t[6]) / 2.
        });
        eprintln!(
            "conv+l2 n={n}: base {base:.3}, fused {fused:.3}, both {combined:.3}, local {local:.3} us, bitwise equal"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan adapter and Qwen4 GGUF"]
fn window_projection_parity() -> Result<()> {
    use super::gguf::{BF16, Q8};
    let gpu = crate::gpu::Gpu::open();
    let graph = DeviceGraph::with_short_windows(gpu, true);
    let checkpoint = Checkpoint::open(std::path::Path::new(super::DEFAULT_DIR))?;
    let mut p = Profiler::new(&graph.device, &graph.queue, true);
    let input = values(8192 * BATCH);
    let mut mismatches = 0;
    let weights = checkpoint.data("output.weight", &[2048, VOCAB], Q8)?;
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &graph.dummy,
        prefix: "blk.0.".into(),
        ops: vec![],
    };
    for t in 0..BATCH {
        graph.write(t * STRIDE + 1024, &input[t * 8192..(t + 1) * 8192]);
    }
    for (cols, rows, kind, head) in [
        (256, 8192, Q8, false),
        (256, 8192, BF16, false),
        (512, 2048, Q8, false),
        (2048, 12288, Q8, false),
        (2048, 512, Q8, false),
        (4096, 2048, Q8, false),
        (8192, 260, Q8, false),
        (8192, 260, BF16, false),
        (2048, 64, BF16, false),
        (2048, 6144, BF16, false),
        (6144, 2048, BF16, false),
        (2048, 32768, Q8, true),
    ] {
        let base = if head { graph.logits + 23 } else { QKV };
        let stride = if head { VOCAB } else { STRIDE };
        if kind == BF16 && cols == 256 {
            b.matrix("hc_ffn_up", kind, cols, rows, 1024, base as u32)?;
        } else if kind == BF16 && matches!(cols, 2048 | 6144) {
            let block = values(65536)
                .into_iter()
                .map(|x| half::bf16::from_f32(x).to_bits())
                .collect::<Vec<_>>();
            let weights = graph.upload(
                "BF16 projection",
                bytemuck::cast_slice(&block.repeat(rows * cols / block.len())),
            );
            b.dispatch(
                "project",
                rows,
                Some(&weights),
                [1024, base as u32, cols as u32, kind],
            );
        } else if kind == BF16 {
            b.matrix("hc_ffn_down_inject", kind, cols, rows, 1024, base as u32)?;
        } else {
            let w = graph.upload_q8("window Q8", &[&weights[..cols * rows / 32 * 34]]);
            b.dispatch(
                "project",
                rows,
                Some(&w),
                [1024, base as u32, cols as u32, kind],
            );
        }
        let mut op = b.ops.pop().unwrap();
        for n in 1..=BATCH {
            let offset = usize::from(head && n < BATCH);
            graph.write(BATCH_INFO, &[(offset + n) as f32, offset as f32]);
            let mut output = None;
            let modes = ["original", "prior", "selected"];
            let mut samples = vec![vec![]; modes.len()];
            for round in 0..6 {
                for step in 0..modes.len() {
                    let slot = (step + round) % modes.len();
                    // A missing store must not reuse the reference kernel's output.
                    if round == 0 {
                        let guard = vec![f32::NAN; rows];
                        for t in 0..BATCH {
                            graph.write(base + t * stride, &guard);
                        }
                    }
                    op.select_window(&graph, slot != 0, false);
                    op.select_block((slot == 2, slot == 2, slot == 2));
                    p.begin();
                    let mut e = graph.encoder();
                    {
                        let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            timestamp_writes: p.timestamps(Stage::Mix),
                            ..Default::default()
                        });
                        for _ in 0..6 {
                            op.run(&mut pass, n, true);
                        }
                    }
                    let data = graph.read(
                        e,
                        base,
                        stride,
                        if round == 0 { rows } else { 1 },
                        if round == 0 { BATCH } else { n },
                        &mut p,
                    )?;
                    if round == 0 {
                        let (active, padding) = data.split_at(n * rows);
                        assert!(padding.iter().all(|v| v.is_nan()));
                        assert!(active.iter().all(|v| v.is_finite()));
                        let original = output.get_or_insert_with(|| active.to_vec());
                        let errors = compare(original, active);
                        if errors > 0 {
                            eprintln!("failed cols={cols} kind={kind} n={n} mode={}", modes[slot]);
                        }
                        mismatches += errors;
                    } else if let Some(g) = &p.stats.gpu {
                        samples[slot].push(g.mixing_and_router_ms * 1000. / 6.);
                    }
                }
            }
            if p.has_gpu_timers() {
                for s in &mut samples {
                    s.sort_by(f64::total_cmp);
                }
                let times = modes
                    .iter()
                    .zip(&samples)
                    .map(|(name, s)| format!("{name}={:.2}", s[2]))
                    .collect::<Vec<_>>()
                    .join(" ");
                eprintln!("{kind} {cols}x{rows} n={n} {times}");
            }
        }
    }
    assert_eq!(mismatches, 0);
    Ok(())
}

// Alternate formats on the same device with identical Q/K/V and no
// expert traffic. Timestamps cover K RoPE, cache write, scores and values.
#[test]
#[ignore = "requires Vulkan timestamps"]
fn compare_kv_attention() -> Result<()> {
    let gpu = crate::gpu::Gpu::open();
    let checkpoint = Checkpoint::default();
    let input = values(128 * 9216);
    let formats = [super::KvCache::F16, super::KvCache::Int8];
    let graphs = formats.map(|format| DeviceGraph::with_kv(gpu, false, format));
    let plans = graphs.each_ref().map(|graph| {
        let format = graph.kv_cache;
        let state = storage(&graph.device, "timed KV", format.target_words(2048) * 4);
        let norm = graph.upload("test norm", bytemuck::cast_slice(&values(256)));
        let mut b = Builder {
            graph,
            checkpoint: &checkpoint,
            state: &state,
            prefix: String::new(),
            ops: vec![],
        };
        b.dispatch("rope", 2, Some(&norm), [QKV as u32 + 8192, 0, 256, 0]);
        b.op("attention_scores", 16 * 33);
        b.op("attention_values", format.value_groups());
        for (i, row) in input.chunks_exact(9216).enumerate() {
            graph.write(i * STRIDE + QKV, row);
        }
        // Seed valid packed history, including the scale planes.
        for start in (0..2048).step_by(128) {
            for i in 0..128 {
                graph.write(i * STRIDE + POSITION, &[(start + i) as f32]);
            }
            let mut enc = graph.encoder();
            b.ops[0].run(&mut enc.begin_compute_pass(&Default::default()), 128, false);
            graph.queue.submit([enc.finish()]);
        }
        b.ops
    });
    let mut profiler = Profiler::new(&graphs[0].device, &graphs[0].queue, true);
    anyhow::ensure!(profiler.has_gpu_timers(), "need GPU timestamps");
    for (n, end) in [(1, 128), (1, 2048), (8, 2048), (128, 2048)] {
        for graph in &graphs {
            for i in 0..n {
                graph.write(i * STRIDE + POSITION, &[(end - n + i) as f32]);
            }
        }
        let mut samples = [vec![], vec![]];
        let repeats = if n == 128 { 4 } else { 32 };
        for round in 0..20 {
            for idx in [round % 2, 1 - round % 2] {
                let graph = &graphs[idx];
                profiler.begin();
                let mut enc = graph.encoder();
                for _ in 0..repeats {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        timestamp_writes: profiler.timestamps(Stage::Attention),
                        ..Default::default()
                    });
                    for op in &plans[idx] {
                        op.run(&mut pass, n, false);
                    }
                }
                let y = graph.read(enc, ATTN, 1, 1, 1, &mut profiler)?;
                assert!(y[0].is_finite());
                if round >= 4 {
                    samples[idx].push(
                        profiler.stats.gpu.as_ref().unwrap().full_attention_ms * 1000.
                            / repeats as f64,
                    );
                }
            }
        }
        let [half, int8] = samples.map(|mut times| {
            times.sort_by(f64::total_cmp);
            (times[7] + times[8]) / 2.
        });
        eprintln!(
            "{} rows={n} context={end}: FP16 {half:.3} us INT8 {int8:.3} us",
            gpu.name()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn journal_prefix_parity() -> Result<()> {
    for short_windows in [false, true] {
        let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), short_windows);
        check_journal_prefix(&graph)?;
    }
    Ok(())
}

fn check_journal_prefix(graph: &DeviceGraph) -> Result<()> {
    use super::layer::{commit_groups, journal_words};
    let checkpoint = Checkpoint::default();
    let initial = values(SIZE);
    let mut data = values(STRIDE * BATCH);
    // Mix near-zero, saturated and intermediate gates across token positions.
    for (t, row) in data.chunks_exact_mut(STRIDE).enumerate() {
        for value in &mut row[BA..BA + 64] {
            *value *= (1 << t) as f32;
        }
    }
    let kernel = graph.upload("conv", bytemuck::cast_slice(&values(8192 * 4)));
    let bf: Vec<u16> = values(8192 * 4)
        .iter()
        .map(|f| (f.to_bits() >> 16) as u16)
        .collect();
    let ple_weight = graph.upload("ple", bytemuck::cast_slice(&bf));
    let bias = graph.upload("bias", bytemuck::cast_slice(&values(32)));
    let decay = graph.upload("decay", bytemuck::cast_slice(&[-0.17f32; 32]));
    for ple in [false, true] {
        let state = storage(&graph.device, "fixture", (SIZE + journal_words(ple)) * 4);
        let build = || {
            let mut b = Builder {
                graph,
                checkpoint: &checkpoint,
                state: &state,
                prefix: String::new(),
                ops: vec![],
            };
            if ple {
                b.dispatch("ple_conv", 128, Some(&ple_weight), [0; 4]);
            }
            b.dispatch("conv", 128, Some(&kernel), [0; 4]);
            b.op("l2_norm", 32);
            b.dispatch("softplus", 1, Some(&bias), [0; 4]);
            b.dispatch("delta_net", 128, Some(&decay), [0; 4]);
            b.op("commit_prefix", commit_groups(ple));
            b.ops
        };
        let normal = build();
        let verify: Vec<_> = normal.iter().map(|op| op.verifier(graph)).collect();
        let expected_kernel = if graph.short_windows() {
            "window_delta"
        } else {
            "verify_delta"
        };
        assert!(verify.iter().any(|op| op.name == expected_kernel));
        let run = |ops: &[Dispatch], n: usize, reset: bool| -> Result<Vec<f32>> {
            if reset {
                graph.write(0, &data);
                graph
                    .queue
                    .write_buffer(&state, 0, bytemuck::cast_slice(&initial));
            }
            graph.write(BATCH_INFO, &[n as f32, 0.]);
            let mut enc = graph.encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for op in ops {
                    op.run(&mut pass, n, false);
                }
            }
            // Compare persistent state and the visible outputs of both mixers.
            let dst = graph.logits;
            enc.copy_buffer_to_buffer(
                &state,
                0,
                &graph.scratch,
                (dst * 4) as u64,
                (SIZE * 4) as u64,
            );
            let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
            let mut result = graph.read(enc, graph.logits, 1, SIZE, 1, &mut profiler)?;
            for (offset, width) in [(QKV, 8192), (ATTN, 4096), (STREAM, 8192)] {
                result.extend(graph.read(
                    graph.encoder(),
                    offset,
                    STRIDE,
                    width,
                    n,
                    &mut profiler,
                )?);
            }
            Ok(result)
        };
        let last = normal.len() - 1;
        let expected: Vec<_> = (1..=BATCH)
            .map(|n| run(&normal[..last], n, true))
            .collect::<Result<_>>()?;
        // Run widest first to leave stale, unaccepted updates in the tail.
        for width in (2..=BATCH).rev() {
            let outputs = run(&verify[..last], width, true)?;
            assert_eq!(compare(&initial, &outputs[..SIZE]), 0);
            let mut start = SIZE;
            for (name, size) in [("QKV", 8192), ("Delta", 4096), ("Stream", 8192)] {
                let end = start + width * size;
                assert_eq!(
                    compare(&expected[width - 1][start..end], &outputs[start..end]),
                    0,
                    "{name} ple={ple} width={width}"
                );
                start = end;
            }
            for keep in 1..=width {
                graph
                    .queue
                    .write_buffer(&state, 0, bytemuck::cast_slice(&initial));
                let actual = run(&verify[last..], keep, false)?;
                assert_eq!(
                    compare(&expected[keep - 1][..SIZE], &actual[..SIZE]),
                    0,
                    "ple={ple} width={width} keep={keep}"
                );
            }
        }
    }
    Ok(())
}

fn execute(
    graph: &DeviceGraph,
    ops: &[Dispatch],
    n: usize,
    initial: &[f32],
    state: &Buffer,
    recurrent: bool,
) -> Result<(Vec<f32>, f64)> {
    graph
        .queue
        .write_buffer(state, 0, bytemuck::cast_slice(initial));
    // A missing write must fail instead of reusing the previous shader's output.
    let poison = [f32::NAN; 4096];
    for t in 0..n {
        graph.write(t * STRIDE + ATTN, &poison);
    }
    let mut profiler = Profiler::new(&graph.device, &graph.queue, true);
    let stage = if recurrent {
        Stage::Recurrent
    } else {
        Stage::Attention
    };
    let mut enc = graph.encoder();
    let record = |enc: &mut wgpu::CommandEncoder, profiler: &mut Profiler| {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            timestamp_writes: profiler.timestamps(stage),
            ..Default::default()
        });
        for op in ops {
            op.run(&mut pass, n, false);
        }
    };
    record(&mut enc, &mut profiler);
    // The regular logits readback is smaller than a full 768-row capture.
    let rows = n.min(BATCH * VOCAB / 4096);
    let mut result = graph.read(enc, ATTN, STRIDE, 4096, rows, &mut profiler)?;
    if n > rows {
        result.extend(graph.read(
            graph.encoder(),
            rows * STRIDE + ATTN,
            STRIDE,
            4096,
            n - rows,
            &mut profiler,
        )?);
    }
    if recurrent {
        let mut enc = graph.encoder();
        enc.copy_buffer_to_buffer(
            state,
            0,
            &graph.scratch,
            (graph.logits * 4) as u64,
            state.size(),
        );
        result.extend(graph.read(enc, graph.logits, 1, SIZE, 1, &mut profiler)?);
    }
    if !profiler.has_gpu_timers() {
        return Ok((result, f64::NAN));
    }
    let repeats = if n == 1 { 40 } else { 5 };
    let mut elapsed = vec![];
    for _ in 0..3 {
        profiler.begin();
        let mut enc = graph.encoder();
        for _ in 0..repeats {
            record(&mut enc, &mut profiler);
        }
        graph.read(enc, ATTN, 1, 1, 1, &mut profiler)?;
        let g = profiler.stats.gpu.take().unwrap_or_default();
        elapsed.push((g.full_attention_ms + g.recurrent_ms) * 1000. / repeats as f64);
    }
    elapsed.sort_by(f64::total_cmp);
    Ok((result, elapsed[1]))
}

// Check representative live columns against an independent FP64
// recurrence. The serial variants also agree bit-for-bit, including the
// updated state. The parallel reduction uses an independent error bound.
fn check_cpu_delta(input: &[f32], initial: &[f32], output: &[f32], n: usize) {
    for (head, col) in [(0, 0), (7, 39), (16, 91), (31, 127)] {
        let base = 98_304 + head * 16384 + col;
        let mut state: [f64; 128] = std::array::from_fn(|j| f64::from(initial[base + j * 128]));
        for (t, row) in input.chunks_exact(8256).take(n).enumerate() {
            let q = head % 16 * 128;
            let k = q + 2048;
            let decay = (f64::from(row[8192 + 32 + head] + 0.5) * f64::from(-0.1f32)).exp();
            let beta = 1. / (1. + (-f64::from(row[8192 + head])).exp());
            let channel = head * 128 + col;
            let prediction: f64 = state
                .iter()
                .zip(&row[k..])
                .map(|(s, &v)| s * f64::from(v))
                .sum();
            let delta = beta * (f64::from(row[4096 + channel]) - decay * prediction);
            let mut sum = 0.;
            for (j, value) in state.iter_mut().enumerate() {
                *value = decay * *value + delta * f64::from(row[k + j]);
                sum += *value * f64::from(row[q + j]);
            }
            let error = f64::from(output[t * 4096 + channel]) - sum / 128f64.sqrt();
            assert!(
                error.abs() < 1e-6,
                "row {t} channel {channel}, error {error}"
            );
        }
        for (j, value) in state.iter().enumerate() {
            let error = f64::from(output[n * 4096 + base + j * 128]) - value;
            assert!(
                error.abs() < 1e-6,
                "head {head} column {col} element {j}, error {error}"
            );
        }
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn prompt_delta_parity() -> Result<()> {
    let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), true);
    let checkpoint = Checkpoint::default();
    let state = storage(&graph.device, "prompt recurrent state", SIZE * 4);
    let initial = values(SIZE);
    let decay = graph.upload("decay", bytemuck::cast_slice(&[-0.1f32; 32]));
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &state,
        prefix: String::new(),
        ops: vec![],
    };
    for name in ["delta_net", "prompt_delta", "greedy_delta", "overlap_delta"] {
        b.dispatch(name, 128, Some(&decay), [0; 4]);
    }
    if crate::gpu::Gpu::open().subgroup_reductions() {
        b.dispatch("stripe_delta", 4096 / 8, Some(&decay), [0; 4]);
    }
    let mut errors = 0;
    let input = values(graph.prefill_limit * 8256);
    for n in [1, 8, 9, 10, 11, 37, 128, 614, 768]
        .into_iter()
        .filter(|&n| n <= graph.prefill_limit)
    {
        graph.write(BATCH_INFO, &[n as f32, 0.]);
        for (t, row) in input.chunks_exact(8256).take(n).enumerate() {
            graph.write(t * STRIDE + QKV, &row[..8192]);
            let mut ba = row[8192..].to_vec();
            for a in &mut ba[32..] {
                *a += 0.5;
            }
            graph.write(t * STRIDE + BA, &ba);
        }
        let (base, old) = execute(&graph, &b.ops[..1], n, &initial, &state, true)?;
        check_cpu_delta(&input, &initial, &base, n);
        for op in &b.ops[1..] {
            if n != 1 && op.name == "greedy_delta" {
                continue;
            }
            let (result, new) =
                execute(&graph, std::slice::from_ref(op), n, &initial, &state, true)?;
            let split = n * 4096;
            eprintln!("{} n={n} {old:.2} -> {new:.2} us", op.name);
            if op.name == "stripe_delta" {
                check_cpu_delta(&input, &initial, &result, n);
                let max = result
                    .iter()
                    .zip(&base)
                    .map(|(a, b)| {
                        let d = (a - b).abs();
                        assert!(d.is_finite());
                        d
                    })
                    .fold(0f32, f32::max);
                eprintln!("max error {max}");
                assert!(max < 1e-6, "parallel delta error {max} at {n} rows");
                continue;
            }
            errors += compare(&base[..split], &result[..split]);
            errors += compare(&base[split..], &result[split..]);
        }
    }
    assert_eq!(errors, 0);
    Ok(())
}

// Compare the actual RoPE writer to a CPU packing of uncompressed K/V,
// then feed those dequantized values to the scalar attention reference.
#[test]
#[ignore = "requires Vulkan"]
fn packed_kv_roundtrip() -> Result<()> {
    for format in [
        super::KvCache::F16,
        super::KvCache::Int8,
        super::KvCache::Int4,
    ] {
        check_packed_kv(format)?;
    }
    Ok(())
}

fn check_packed_kv(format: super::KvCache) -> Result<()> {
    let graph = DeviceGraph::with_kv(crate::gpu::Gpu::open(), false, format);
    let checkpoint = Checkpoint::default();
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let norm = graph.upload("test norm", bytemuck::cast_slice(&values(256)));
    let state = storage(&graph.device, "reference KV", 128 * 1024 * 4);
    let packed = storage(&graph.device, "packed KV", format.target_words(128) * 4);
    let mut baseline = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &state,
        prefix: String::new(),
        ops: vec![],
    };
    let mut packed_plan = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &packed,
        prefix: String::new(),
        ops: vec![],
    };
    let config = [QKV as u32 + 8192, 0, 256, 0];
    baseline.dispatch("reference_rope", 2, Some(&norm), config);
    baseline.op("reference_attention", 16);
    packed_plan.dispatch("rope", 2, Some(&norm), config);
    packed_plan.op("attention_scores", 16 * 33);
    packed_plan.op("attention_values", format.value_groups());
    let n = 128;
    let mut input = values(n * 9216);
    // Verify all-zero groups on each side of a page boundary.
    for row in [63, 64] {
        let start = row * 9216 + 8192;
        input[start + 64..start + 128].fill(0.);
        input[start + 960..start + 1024].fill(0.);
    }
    for row in 0..n {
        graph.write(row * STRIDE + POSITION, &[row as f32]);
        graph.write(row * STRIDE + QKV, &input[row * 9216..(row + 1) * 9216]);
    }
    let mut encoder = graph.encoder();
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        baseline.ops[0].run(&mut pass, n, false);
        packed_plan.ops[0].run(&mut pass, n, false);
    }
    let read = |mut enc: wgpu::CommandEncoder, buf: &Buffer, p: &mut Profiler| {
        enc.copy_buffer_to_buffer(
            buf,
            0,
            &graph.scratch,
            (graph.logits * 4) as u64,
            buf.size(),
        );
        graph.read(enc, graph.logits, 1, (buf.size() / 4) as usize, 1, p)
    };
    let full = read(encoder, &state, &mut profiler)?;
    let words = read(graph.encoder(), &packed, &mut profiler)?;
    let rounded = if matches!(format, super::KvCache::Int8 | super::KvCache::Int4) {
        check_quantized_words(&full, &words, format)
    } else {
        check_half_words(&full, &words)
    };
    let (expected, _) = execute(&graph, &baseline.ops[1..], n, &rounded, &state, false)?;
    let (actual, _) = execute(&graph, &packed_plan.ops[1..], n, &words, &packed, false)?;
    // Packed readers accumulate several channels per lane. Compare the final
    // FP32 arithmetic numerically, keeping exact equality for storage above.
    let mut peak = 0f32;
    for (&a, &b) in expected.iter().zip(&actual) {
        assert!(a.is_finite() && b.is_finite());
        peak = peak.max((a - b).abs());
    }
    eprintln!(
        "{format:?}: {} packed values verified, peak attention error {peak:e}",
        rounded.len()
    );
    assert!(peak < 1e-7);
    Ok(())
}

fn check_half_words(full: &[f32], words: &[f32]) -> Vec<f32> {
    let quantized = full
        .iter()
        .map(|&v| half::f16::from_f32(v))
        .collect::<Vec<_>>();
    for t in 0..full.len() / 1024 {
        let page = t / 64 * 32768;
        for ch in 0..512 {
            let key = page + ch / 2 * 64 + t % 64;
            let val = page + 16384 + (t % 64) * 256 + ch / 2;
            for (word, src) in [(key, t * 1024 + ch), (val, t * 1024 + 512 + ch)] {
                let bits = (words[word].to_bits() >> ((ch % 2) * 16)) as u16;
                assert_eq!(
                    bits,
                    quantized[src].to_bits(),
                    "position {t}, channel {ch}, source {src}"
                );
            }
        }
    }
    quantized.iter().map(|v| v.to_f32()).collect()
}

fn check_quantized_words(full: &[f32], words: &[f32], format: super::KvCache) -> Vec<f32> {
    let lanes = format.values_per_word();
    let stride = 512 / lanes + 8;
    let peak_code = if lanes == 8 { 7. } else { 127. };
    let mut rounded = Vec::with_capacity(full.len());
    for (t, row) in full.chunks_exact(1024).enumerate() {
        let page = t / 64 * 128 * stride;
        for (block, group) in row.chunks_exact(64).enumerate() {
            let offset = |word: usize| {
                if block < 8 {
                    page + word * 64 + t % 64
                } else {
                    page + (64 + t % 64) * stride + word
                }
            };
            let scale = words[offset(stride - 8 + block % 8)];
            let peak = group.iter().fold(0f32, |a, v| a.max(v.abs()));
            assert!((scale - peak / peak_code).abs() <= 2. * f32::EPSILON * scale);
            for (i, &v) in group.iter().enumerate() {
                let bits = words[offset(block % 8 * (64 / lanes) + i / lanes)].to_bits();
                let byte = (bits >> (8 * (i % 4))) as i8;
                let byte = if lanes == 4 {
                    byte
                } else if i % 8 < 4 {
                    byte << 4 >> 4
                } else {
                    byte >> 4
                };
                assert!(f32::from(byte).abs() <= peak_code);
                // Division may land on opposite sides of a half-integer on GPU and CPU.
                assert_ne!(byte, i8::MIN);
                let reconstructed = f32::from(byte) * scale;
                if scale == 0. {
                    assert_eq!(byte, 0);
                }
                assert!(
                    (reconstructed - v).abs() <= 0.5001 * scale,
                    "row {t} block {block} channel {i}: {reconstructed} vs {v}, scale {scale}"
                );
                rounded.push(reconstructed);
            }
        }
    }
    rounded
}

#[test]
#[ignore = "requires Vulkan"]
fn mixer_parity() -> Result<()> {
    let graph = DeviceGraph::new(crate::gpu::Gpu::open());
    let checkpoint = Checkpoint::default();
    let state = storage(&graph.device, "test KV", 2048 * 1024 * 4);
    let kv = values(2048 * 1024);
    let mut tiled = vec![0f32; kv.len()];
    for t in 0..2048 {
        let page = t / 64 * 65536;
        for ch in 0..512 {
            tiled[page + ch * 64 + t % 64] = kv[t * 1024 + ch];
            tiled[page + 32768 + t % 64 * 512 + ch] = kv[t * 1024 + 512 + ch];
        }
    }
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &state,
        prefix: String::new(),
        ops: vec![],
    };
    let norm = graph.upload("test norm", bytemuck::cast_slice(&values(256)));
    // Write fresh K and V for the current rows. The rest of the KV cache
    // contains deterministic past values, as well as masked future rows.
    b.dispatch(
        "reference_rope",
        2,
        Some(&norm),
        [QKV as u32 + 8192, 0, 256, 0],
    );
    b.op("reference_attention", 16);
    b.dispatch("rope", 2, Some(&norm), [QKV as u32 + 8192, 0, 256, 0]);
    b.op("attention_scores", 16 * 33);
    b.op("attention_values", 16 * 4);
    const INPUT: usize = 9216;
    let input = values(128 * INPUT);
    let mut errors = 0;
    for (n, count) in [
        (1, 1),
        (1, 37),
        (1, 64),
        (1, 65),
        (3, 66),
        (1, 681),
        (1, 2048),
        (8, 2048),
        (128, 614),
    ] {
        for t in 0..n {
            graph.write(t * STRIDE + POSITION, &[(count - n + t) as f32]);
            graph.write(t * STRIDE + QKV, &input[t * INPUT..(t + 1) * INPUT]);
        }
        let (base, old) = execute(&graph, &b.ops[..2], n, &kv, &state, false)?;
        let (new, fast) = execute(&graph, &b.ops[2..], n, &tiled, &state, false)?;
        eprintln!("attention n={n} context={count}: {old:.1} -> {fast:.1} us");
        errors += compare(&base, &new);
    }
    let state = storage(&graph.device, "test recurrent", SIZE * 4);
    let initial = values(SIZE);
    let decay = graph.upload("decay", bytemuck::cast_slice(&[-0.1f32; 32]));
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &state,
        prefix: String::new(),
        ops: vec![],
    };
    b.dispatch("reference_delta", 32, Some(&decay), [0; 4]);
    b.dispatch("delta_net", 128, Some(&decay), [0; 4]);
    for n in [1, 8, 128] {
        graph.write(BATCH_INFO, &[n as f32, 0.]);
        for t in 0..n {
            graph.write(t * STRIDE + QKV, &input[t * INPUT..t * INPUT + 8192]);
            let mut ba = input[t * INPUT + 8192..t * INPUT + 8192 + 64].to_vec();
            for v in &mut ba[32..] {
                *v += 0.5;
            }
            graph.write(t * STRIDE + BA, &ba);
        }
        let (base, old) = execute(&graph, &b.ops[..1], n, &initial, &state, true)?;
        let (new, fast) = execute(&graph, &b.ops[1..], n, &initial, &state, true)?;
        eprintln!("delta n={n}: {old:.1} -> {fast:.1} us");
        errors += compare(&base, &new);
    }
    assert_eq!(errors, 0);
    Ok(())
}
