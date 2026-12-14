//! Measure real verification shapes before exposing a different precision to users.
use super::*;
use crate::qwen::{DEFAULT_DIR, PrefillKernel, gguf::Q8, profile::Stage};
use std::path::Path;

fn compile(graph: &DeviceGraph, name: &str, body: &str) -> Result<ComputePipeline> {
    let source = format!(
        "enable f16;\nenable wgpu_cooperative_matrix;\n{}\n{}\n{}",
        concat!(
            include_str!("../kernels/moe_layout.wgsl"),
            "\n",
            include_str!("../kernels/common.wgsl")
        ),
        include_str!("../kernels/core.wgsl"),
        body,
    )
    .replace("LOGIT_OFFSET", &graph.logits.to_string())
    .replace("JOB_OFFSET", &JOBS.to_string());
    let device = &graph.device;
    let scope = device.push_error_scope(ErrorFilter::Validation);
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(name),
        source: ShaderSource::Wgsl(source.into()),
    });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some(name),
        bind_group_layouts: &[Some(&graph.layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(name),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(name),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(err) = cubecl::future::block_on(scope.pop()) {
        anyhow::bail!("{err}");
    }
    Ok(pipeline)
}

fn metrics(reference: &[f32], output: &[f32], width: usize) -> (usize, f64, usize) {
    let mut changed = 0;
    let mut norm = 0.;
    let mut error = 0.;
    for (&a, &b) in reference.iter().zip(output) {
        changed += usize::from(a.to_bits() != b.to_bits());
        norm += f64::from(a).powi(2);
        error += (f64::from(a) - f64::from(b)).powi(2);
    }
    let argmax = |row: &[f32]| {
        row.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    let flips = reference
        .chunks_exact(width)
        .zip(output.chunks_exact(width))
        .filter(|(a, b)| argmax(a) != argmax(b))
        .count();
    (changed, (error / norm).sqrt(), flips)
}

#[test]
#[ignore = "run alone with Qwen4 weights, cooperative matrices and Vulkan timestamps"]
fn compare_verification_matrices() -> Result<()> {
    let gpu = PrefillKernel::Matrix.gpu()?;
    let graph = DeviceGraph::with_short_windows(gpu, true);
    let mut timer = Profiler::new(&graph.device, &graph.queue, true);
    ensure!(timer.has_gpu_timers());
    let checkpoint = Checkpoint::open(Path::new(DEFAULT_DIR))?;
    let mut plans = vec![
        ("previous".to_owned(), None, 1),
        ("packed".to_owned(), None, 1),
    ];
    let matrix = include_str!("../kernels/verify_matrix.wgsl");
    for k in [32, 64, 128] {
        let shader = matrix.replace("VERIFY_K", &k.to_string());
        let pipeline = compile(&graph, "verify_matrix", &shader)?;
        plans.push((format!("matrix{k}"), Some(pipeline), 32));
    }
    let mut seed = 12345678u32;
    for t in 0..BATCH {
        let input: Vec<_> = (0..4096)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608. - 1.
            })
            .collect();
        graph.write(t * STRIDE + 1024, &input);
    }
    eprintln!("matrix_trial,tensor,rows,kernel,us,changed,relative_l2,argmax_changes");
    for (name, cols, rows) in [
        ("blk.0.attn_qkv_gate.weight", 2048, 12288),
        ("blk.0.ssm_out.weight", 4096, 2048),
        ("blk.3.attn_q.weight", 2048, 8192),
        ("output.weight", 2048, 32768),
    ] {
        let head = name == "output.weight";
        let base = if head { graph.logits + 23 } else { 30000 };
        let stride = if head { VOCAB } else { STRIDE };
        let data = checkpoint.data(name, &[cols, if head { VOCAB } else { rows }], Q8)?;
        let weight = graph.upload_q8(name, &[&data[..rows * cols / 32 * 34]]);
        let mut builder = Builder {
            graph: &graph,
            checkpoint: &checkpoint,
            state: &graph.dummy,
            prefix: String::new(),
            ops: vec![],
        };
        builder.dispatch(
            "project",
            rows,
            Some(&weight),
            [1024, base as u32, cols as u32, Q8],
        );
        let op = builder.ops.pop().unwrap();
        let mut previous = op.clone();
        previous.select_block((true, true, false));
        for n in [4, 5, 6, 7, 8] {
            let offset = usize::from(head && n < BATCH);
            graph.write(BATCH_INFO, &[(n + offset) as f32, offset as f32]);
            let mut samples = vec![vec![]; plans.len()];
            let mut results = vec![];
            let mut reference = vec![];
            let guard = vec![f32::NAN; rows];
            for round in 0..=7 {
                for step in 0..plans.len() {
                    let index = (step + round) % plans.len();
                    let (_, pipeline, divisor) = &plans[index];
                    if round == 0 {
                        for t in 0..BATCH {
                            graph.write(base + t * stride, &guard);
                        }
                    }
                    timer.begin();
                    let mut encoder = graph.encoder();
                    {
                        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                            timestamp_writes: timer.timestamps(Stage::Mix),
                            ..Default::default()
                        });
                        for _ in 0..6 {
                            if let Some(pipe) = pipeline {
                                pass.set_pipeline(pipe);
                                pass.set_bind_group(0, &op.bindings, &[]);
                                pass.dispatch_workgroups(op.groups / divisor, 1, 1);
                            } else if index == 0 {
                                previous.run(&mut pass, n, true);
                            } else {
                                op.run(&mut pass, n, true);
                            }
                        }
                    }
                    if round == 0 {
                        let data = graph.read(encoder, base, stride, rows, BATCH, &mut timer)?;
                        let (active, padding) = data.split_at(n * rows);
                        ensure!(
                            padding.iter().all(|v| v.is_nan())
                                && active.iter().all(|v| v.is_finite())
                        );
                        if index == 0 {
                            reference = active.to_vec();
                        }
                        let m = metrics(&reference, active, rows);
                        if pipeline.is_none() {
                            ensure!(m.0 == 0, "{name} {n} {m:?}");
                        }
                        ensure!(m.1 < 0.002, "{name} {n} {:?} {m:?}", plans[index].0);
                        results.push(m);
                    } else {
                        graph.read(encoder, base, stride, 1, 1, &mut timer)?;
                        samples[index].push(
                            timer.stats.gpu.as_ref().unwrap().mixing_and_router_ms * 1000. / 6.,
                        );
                    }
                }
            }
            for (i, s) in samples.iter_mut().enumerate() {
                s.sort_by(f64::total_cmp);
                let (changed, rel, flips) = results[i];
                eprintln!(
                    "matrix_trial,{name},{n},{},{:.3},{changed},{rel:.8},{flips}",
                    plans[i].0,
                    s[s.len() / 2]
                );
            }
        }
    }
    Ok(())
}

// Select one input dimension at a time. The result is an independent
// lookup into the original GGUF block, even when all GPU kernels use
// the reordered representation. Include a split between stacked rows.
#[test]
#[ignore = "requires Vulkan"]
fn aligned_q8_matches_gguf() -> Result<()> {
    const WIDTH: usize = 2048;
    const ROWS: usize = 8;
    const OUT: usize = 6000;
    let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), true);
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let mut raw = Vec::new();
    for i in 0..ROWS * WIDTH / 32 {
        raw.extend(half::f16::from_f32((i + 1) as f32 / 256.).to_le_bytes());
        raw.extend((0..32).map(|k| (73 * i + 251 * k) as u8));
    }
    let (first, second) = raw.split_at(3 * WIDTH / 32 * 34);
    let weights = graph.upload_q8("Q8 test stripe", &[first, second]);
    let mut b = Builder {
        graph: &graph,
        checkpoint: &Checkpoint::default(),
        state: &graph.dummy,
        prefix: String::new(),
        ops: vec![],
    };
    b.dispatch(
        "project",
        ROWS,
        Some(&weights),
        [1024, OUT as u32, WIDTH as u32, Q8],
    );
    let op = b.ops.pop().unwrap();
    // Walk all 256 positions in a stripe across different input blocks.
    for (start, n) in [(0, 1), (63, 8), (0, 64), (64, 64), (128, 64), (192, 64)] {
        let index = |i: usize| i + (i % 8) * 256;
        graph.write(BATCH_INFO, &[n as f32, 0.]);
        for t in 0..n {
            let mut one = [0.; WIDTH];
            one[index(start + t)] = 1.;
            graph.write(STRIDE * t + 1024, &one);
        }
        let mut enc = graph.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            op.run(&mut pass, n, true);
        }
        let actual = graph.read(enc, OUT, STRIDE, ROWS, n, &mut profiler)?;
        for (i, value) in actual.into_iter().enumerate() {
            let pos = (i % ROWS) * WIDTH + index(start + i / ROWS);
            let block = &raw[pos / 32 * 34..];
            let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            assert_eq!(
                value,
                scale * block[2 + pos % 32] as i8 as f32,
                "position {pos}"
            );
        }
    }
    Ok(())
}
