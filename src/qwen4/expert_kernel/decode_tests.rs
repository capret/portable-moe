//! Decode-width experiments on resident GGUF weights. One real Qwen4 layer,
//! with controlled slot reuse and no model load or routing overhead.
use super::*;
use crate::qwen4::{
    DEFAULT_DIR, PrefillKernel,
    device::{BATCH, Builder, STRIDE},
    gguf::Checkpoint,
    profile::{Profiler, Stage},
    routing::Experts,
};
use std::{fs::OpenOptions, io::Write, path::Path};

const MIX: usize = 25600;
const HIDDEN: usize = 60000;
const PARTS: usize = 64096;
const WIDTH: usize = 2048;

fn assignments(n: usize, reuse: usize) -> Vec<[f32; 3]> {
    (0..n * TOP)
        .map(|i| {
            let t = i / TOP;
            let slot = t / reuse * TOP + (i + t) % TOP;
            [i as f32, slot as f32, (i % TOP + 1) as f32 / 36.]
        })
        .collect()
}

// Force one padded tile per slot even below the prompt kernel's threshold.
fn pad(jobs: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let mut out = vec![];
    for slot in 0..BATCH * TOP {
        let start = out.len();
        out.extend(jobs.iter().copied().filter(|job| job[1] as usize == slot));
        if out.len() > start {
            out.resize(start + ROWS, [-1., 0., 0.]);
        }
    }
    out
}

fn compare(expected: &[f32], actual: &[f32], n: usize, exact: bool) -> f64 {
    assert_eq!(expected.len(), actual.len());
    assert!(actual[n * TOP * WIDTH..].iter().all(|v| v.is_nan()));
    let mut worst = 0.0_f64;
    for (a, b) in expected
        .chunks_exact(WIDTH)
        .zip(actual.chunks_exact(WIDTH))
        .take(n * TOP)
    {
        assert!(a.iter().chain(b).all(|v| v.is_finite()));
        if exact {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        let diff = a
            .iter()
            .zip(b)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum::<f64>();
        let norm = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
        assert!(norm > 0.);
        worst = worst.max((diff / norm).sqrt());
    }
    assert!(worst < 0.003, "worst relative L2 {worst}");
    worst
}

fn resident_ops(
    graph: &DeviceGraph,
    checkpoint: &Checkpoint,
    layer: usize,
    slots: usize,
) -> Result<Vec<Dispatch>> {
    let experts = Experts::load(checkpoint, layer)?;
    let mut bytes = vec![];
    for id in 0..slots {
        for part in experts.parts((id * 73 + 21) % EXPERTS) {
            bytes.extend_from_slice(part);
        }
    }
    let pool = graph.upload("decode experts", &bytes);
    let mut builder = Builder {
        graph,
        checkpoint,
        state: &graph.dummy,
        prefix: String::new(),
        ops: vec![],
    };
    builder.dispatch("expert_gate_up", 512, Some(&pool), [0; 4]);
    builder.dispatch("expert_down", WIDTH, Some(&pool), [0; 4]);
    let mut seed = 91u32;
    for t in 0..BATCH {
        let row: Vec<_> = (0..WIDTH)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608. - 1.
            })
            .collect();
        graph.write(t * STRIDE + MIX, &row);
    }
    Ok(builder.ops)
}

// A host wave can contain a non-contiguous subset of ranks and tokens.
// Verify both projections, including untouched rows on either side of a job.
#[test]
#[ignore = "requires a Vulkan adapter and Qwen4 GGUF"]
fn decode_expert_sparse_waves() -> Result<()> {
    let gpu = crate::gpu::Gpu::open();
    let graph = DeviceGraph::with_short_windows(gpu, true);
    let mut timer = Profiler::new(&graph.device, &graph.queue, false);
    let checkpoint = Checkpoint::open(Path::new(DEFAULT_DIR))?;
    let guard = vec![f32::NAN; TOP * (512 + WIDTH)];
    for layer in [0, 21, 39] {
        let ops = resident_ops(&graph, &checkpoint, layer, TOP)?;
        let fast = Dispatch::decode_experts(&graph, &ops).unwrap();
        for n in 1..=BATCH {
            let jobs: Vec<_> = assignments(n, n).into_iter().rev().step_by(3).collect();
            graph.write(JOBS, bytemuck::cast_slice(&jobs));
            let mut active = [false; BATCH * TOP];
            for job in &jobs {
                active[job[0] as usize] = true;
            }
            let mut run = |gate: &Dispatch, down: &Dispatch| -> Result<Vec<f32>> {
                for t in 0..BATCH {
                    graph.write(t * STRIDE + HIDDEN, &guard);
                }
                let mut encoder = graph.encoder();
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    gate.run(&mut pass, jobs.len(), false);
                    down.run(&mut pass, jobs.len(), false);
                }
                graph.read(encoder, HIDDEN, STRIDE, guard.len(), BATCH, &mut timer)
            };
            let expected = run(&ops[0], &ops[1])?;
            for down in [&fast[1], &ops[1]] {
                let actual = run(&fast[0], down)?;
                for (t, row) in actual.chunks_exact(guard.len()).enumerate() {
                    for (i, &v) in row.iter().enumerate() {
                        let rank = if i < TOP * 512 {
                            i / 512
                        } else {
                            (i - TOP * 512) / WIDTH
                        };
                        if active[t * TOP + rank] {
                            assert!(v.is_finite());
                            assert_eq!(
                                v.to_bits(),
                                expected[t * guard.len() + i].to_bits(),
                                "layer {layer}, width {n}, token {t}, offset {i}"
                            );
                        } else {
                            assert!(v.is_nan());
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "manual decode-width experiment with a matrix-capable GPU and Qwen4 GGUF"]
fn time_decode_experts() -> Result<()> {
    let gpu = PrefillKernel::Matrix.gpu()?;
    let graph = DeviceGraph::with_short_windows(gpu, true);
    let mut timer = Profiler::new(&graph.device, &graph.queue, true);
    assert!(timer.has_gpu_timers());
    let matrices = Matrices::compile_shape(&graph, ROWS, 16, "LOGITS", Matrices::STEPS)?;
    let checkpoint = Checkpoint::open(Path::new(DEFAULT_DIR))?;
    let ops = resident_ops(&graph, &checkpoint, 21, BATCH * TOP)?;
    let fast = Dispatch::decode_experts(&graph, &ops).unwrap();
    let mut file = std::env::var_os("MOE_DECODE_TILES_FILE")
        .map(|path| OpenOptions::new().create_new(true).write(true).open(path))
        .transpose()?;
    if let Some(f) = &mut file {
        writeln!(f, "rows,reuse,round,kernel,gate_us,down_us,relative_l2")?;
    }
    eprintln!("adapter {}", gpu.name());
    const REPS: usize = 4;
    for (n, reuse) in [
        (1, 1),
        (2, 1),
        (2, 2),
        (4, 1),
        (4, 2),
        (4, 4),
        (8, 1),
        (8, 2),
        (8, 4),
        (8, 8),
    ] {
        let jobs = assignments(n, reuse);
        let packed = pad(&jobs);
        graph.write(JOBS - 1, &[0.]);
        graph.write(JOBS, bytemuck::cast_slice(&jobs));
        graph.write(graph.logits, bytemuck::cast_slice(&packed));
        let mut reference = None;
        let mut variants = [
            ("standard", ops.as_slice(), false, vec![], 0.),
            ("decode", fast.as_slice(), false, vec![], 0.),
            ("matrix", ops.as_slice(), true, vec![], 0.),
        ];
        for round in 0..=9 {
            for (name, ops, matrix, samples, error) in &mut variants {
                if round == 0 {
                    let guard = vec![f32::NAN; TOP * (512 + WIDTH)];
                    for t in 0..BATCH {
                        graph.write(t * STRIDE + HIDDEN, &guard);
                    }
                }
                timer.begin();
                let mut encoder = graph.encoder();
                for (i, stage) in [Stage::Routed, Stage::Shared].into_iter().enumerate() {
                    let op = &ops[i];
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        timestamp_writes: timer.timestamps(stage),
                        ..Default::default()
                    });
                    for _ in 0..REPS {
                        if *matrix {
                            op.run_matrix(&mut pass, &matrices[i], packed.len() / ROWS);
                        } else {
                            op.run(&mut pass, jobs.len(), false);
                        }
                    }
                }
                let data = if round == 0 {
                    graph.read(encoder, PARTS, STRIDE, TOP * WIDTH, BATCH, &mut timer)?
                } else {
                    graph.read(encoder, PARTS, STRIDE, 1, 1, &mut timer)?
                };
                if round == 0 {
                    let expected = reference.get_or_insert_with(|| data.clone());
                    *error = compare(expected, &data, n, !*matrix);
                } else {
                    let g = timer.stats.gpu.as_ref().unwrap();
                    let gate = g.routed_experts_ms * 1000. / REPS as f64;
                    let down = g.shared_and_combine_ms * 1000. / REPS as f64;
                    samples.push((gate, down));
                    if let Some(f) = &mut file {
                        writeln!(
                            f,
                            "{n},{reuse},{round},{name},{gate:.5},{down:.5},{error:.7}"
                        )?;
                    }
                }
            }
            variants.rotate_left(1);
        }
        for (name, _, _, mut times, _) in variants {
            times.sort_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
            let (g, d) = times[times.len() / 2];
            eprintln!("{n}/{reuse} {name}: {g:.1} + {d:.1} = {:.1} us", g + d);
        }
    }
    Ok(())
}
