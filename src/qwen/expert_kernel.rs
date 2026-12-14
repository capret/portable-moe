//! Optional cooperative matrix execution for packed routed experts.
//! Reorder jobs only after the scheduler has pinned all slots in the wave.
use super::{
    EXPERTS, MAX_PREFILL, TOP,
    device::{DeviceGraph, Dispatch, JOBS, VOCAB},
};
use anyhow::Result;
use wgpu::{ComputePass, ComputePipeline};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExpertKernel {
    #[default]
    Standard,
    Matrix,
}

impl std::str::FromStr for ExpertKernel {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "standard" => Ok(Self::Standard),
            "matrix" => Ok(Self::Matrix),
            _ => anyhow::bail!("expected --expert-kernel standard|matrix"),
        }
    }
}

impl super::Engine {
    /// Interleave down-weight copies with scalar gate/up jobs on
    /// GPU-planned prompt waves. Other waves keep separate fills.
    pub fn set_transfer_overlap(&mut self, enable: bool) -> Result<()> {
        anyhow::ensure!(
            self.turns.iter().all(Option::is_none),
            "change transfers between requests"
        );
        let Some(matrices) = self.graph.expert_matrices.as_ref() else {
            anyhow::ensure!(!enable, "transfer overlap requires matrix experts");
            return Ok(());
        };
        if matrices.overlap.is_some() == enable {
            return Ok(());
        }
        if enable {
            anyhow::ensure!(self.gpu_layers > 0, "transfer overlap requires GPU routing");
            self.graph.expert_matrices = Some(matrices.interleaved(&self.graph)?);
        } else {
            self.graph.expert_matrices.as_mut().unwrap().overlap = None;
        }
        Ok(())
    }

    /// Switch an already matrix-capable engine back and forth without
    /// touching the weights. A cached prefix used the previous arithmetic.
    pub fn set_expert_kernel(&mut self, kernel: ExpertKernel) -> Result<()> {
        anyhow::ensure!(
            kernel == ExpertKernel::Standard || self.graph.expert_matrices.is_some(),
            "initialize the engine with --expert-kernel matrix to enable expert matrices"
        );
        self.graph.expert_kernel = kernel;
        Ok(())
    }
}

pub(super) const ROWS: usize = 16;
pub(super) const MIN_ROWS: usize = 8;
// After the host reads the routing scores, the first logits row is free
// until the output head. Even worst-case padding fits in that row, below
// the GPU prompt planner's feedback and away from DFlash captures.
const _: () = assert!(3 * (MAX_PREFILL * TOP + EXPERTS * (ROWS - 1)) <= VOCAB);

pub(super) struct Tiles {
    #[cfg(test)]
    legacy: bool,
    pub scalar: usize,
    /// Number of 32-row groups at the front of the matrix region.
    pub pairs: usize,
    pub count: usize,
    pub rows: usize,
}

impl Tiles {
    /// Keep the single-row jobs first. Each subsequent tile has the same
    /// slot throughout and a negative assignment for every padded row.
    pub fn pack(jobs: &mut Vec<[f32; 3]>, pair: bool) -> Self {
        let mut counts = [0; EXPERTS];
        for job in jobs.iter() {
            counts[job[1] as usize] += 1;
        }
        let mut scalar = 0;
        let mut count = 0;
        let mut pairs = 0;
        let mut starts = [0; EXPERTS];
        let mut tails = [0; EXPERTS];
        for (slot, &len) in counts.iter().enumerate() {
            if len < MIN_ROWS {
                scalar += len;
            } else {
                let tiles = len.div_ceil(ROWS);
                starts[slot] = pairs * 2 * ROWS;
                tails[slot] = (count - 2 * pairs) * ROWS;
                if pair {
                    pairs += tiles / 2;
                }
                count += tiles;
            }
        }
        // The former scheduler fell back to scalar math when a padded wave
        // would have overlapped a DFlash capture. Retain this for comparisons.
        #[cfg(test)]
        if !pair && JOBS + 3 * (scalar + count * ROWS) > super::draft::CAPTURE as usize {
            return Self {
                legacy: true,
                scalar: jobs.len(),
                pairs: 0,
                count: 0,
                rows: 0,
            };
        }
        let rows = jobs.len() - scalar;
        if rows > 0 {
            let mut packed = vec![[-1., 0., 0.]; scalar + count * ROWS];
            let mut single = 0;
            let mut seen = [0; EXPERTS];
            for &job in jobs.iter() {
                let slot = job[1] as usize;
                if counts[slot] < MIN_ROWS {
                    packed[single] = job;
                    single += 1;
                } else {
                    let row = seen[slot];
                    seen[slot] += 1;
                    let dst = if !pair {
                        tails[slot] + row
                    } else if row < counts[slot].div_ceil(ROWS) / 2 * 2 * ROWS {
                        starts[slot] + row
                    } else {
                        pairs * 2 * ROWS + tails[slot] + row % ROWS
                    };
                    packed[scalar + dst] = job;
                }
            }
            *jobs = packed;
        }
        Self {
            #[cfg(test)]
            legacy: !pair,
            scalar,
            pairs,
            count,
            rows,
        }
    }

    pub fn upload(&self, graph: &DeviceGraph, jobs: &[[f32; 3]]) {
        #[cfg(test)]
        if self.legacy {
            graph.write(JOBS - 1, &[self.scalar as f32]);
            graph.write(JOBS, bytemuck::cast_slice(jobs));
            return;
        }
        let (scalar, matrix) = jobs.split_at(self.scalar);
        if !scalar.is_empty() {
            graph.write(JOBS, bytemuck::cast_slice(scalar));
        }
        if !matrix.is_empty() {
            graph.write(JOBS - 1, &[(self.pairs * 2 * ROWS) as f32]);
            graph.write(graph.logits, bytemuck::cast_slice(matrix));
        }
    }
}

#[derive(Clone)]
pub(super) struct Matrices {
    pub overlap: Option<ComputePipeline>,
    // Host-planned waves retain scalar jobs for sparsely selected experts.
    // Use the same packed projections as the GPU's indirect planner.
    scalar: Option<[(ComputePipeline, u32); 2]>,
    pub single: [ComputePipeline; 2],
    pub paired: [ComputePipeline; 2],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Projection {
    GateUp,
    Down,
}

impl Matrices {
    // One K-quant block per iteration, staged in 16-column steps.
    const STEPS: usize = 256 / 16;

    pub fn compile(graph: &DeviceGraph) -> Result<Self> {
        // Keep the same 16-wide FP32 accumulation order. Loading four
        // fragments ahead limits register pressure on fixed-width wave32.
        // Other subgroup configurations retain the full 256-value block.
        let ahead = if graph.fixed_wave32 { 4 } else { Self::STEPS };
        // Keep the production schedule identical to the reference for
        // prompt replay. A mixed fill/gate dispatch has intermittently
        // changed routing on the same input across warm requests.
        Ok(Self {
            overlap: None,
            scalar: graph.packed_projections(),
            single: Self::compile_shape(graph, ROWS, 16, "LOGITS", ahead)?,
            paired: Self::compile_shape(graph, 2 * ROWS, 16, "LOGITS", ahead)?,
        })
    }

    pub fn interleaved(&self, graph: &DeviceGraph) -> Result<Self> {
        Ok(Self {
            overlap: Some(graph.fill_and_gate()),
            ..self.clone()
        })
    }

    #[cfg(test)]
    pub fn direct(graph: &DeviceGraph) -> Result<Self> {
        Ok(Self {
            overlap: None,
            scalar: None,
            single: Self::compile_shape(graph, ROWS, 16, "LOGITS", 0)?,
            paired: Self::compile_shape(graph, 2 * ROWS, 16, "LOGITS", 0)?,
        })
    }

    #[cfg(test)]
    pub fn legacy(&self, graph: &DeviceGraph) -> Result<Self> {
        Ok(Self {
            overlap: None,
            scalar: None,
            single: Self::compile_shape(graph, ROWS, 64, "JOBS", 0)?,
            paired: self.paired.clone(),
        })
    }

    fn compile_shape(
        graph: &DeviceGraph,
        rows: usize,
        depth: usize,
        tile_base: &str,
        ahead: usize,
    ) -> Result<[ComputePipeline; 2]> {
        let source = concat!(
            "enable f16;\nenable wgpu_cooperative_matrix;\n@group(0) @binding(0) var<storage,read> weights:array<u32>;\n",
            concat!(include_str!("kernels/moe_layout.wgsl"), "\n", include_str!("kernels/common.wgsl")),
            "\n",
            include_str!("kernels/kquant.wgsl"),
            "\n",
            include_str!("kernels/moe.wgsl"),
            "\n",
            include_str!("kernels/expert_matrix.wgsl"),
        )
        .replace("MIXED_DOWN", &graph.model.profile().mixed_down.to_string())
        .replace("LOGIT_OFFSET", &graph.logits.to_string())
        .replace("TILE_BODY", &Self::tile_body(ahead))
        // A fixed 32-lane subgroup needs just one pair of accumulators.
        // Keep the variable-width condition directly dependent on the
        // uniform load so the shader validator can prove uniformity.
        .replace("SECOND_TILE", if graph.fixed_wave32 { "false" } else { "groups==LANES/64u" })
        .replace("MATRIX_ROWS", &rows.to_string())
        .replace("TILE_DEPTH", &depth.to_string())
        .replace("TILE_BASE", tile_base)
        .replace("JOB_OFFSET", &JOBS.to_string());
        let device = &graph.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Qwen expert matrices"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Qwen expert matrices"),
            bind_group_layouts: &[Some(&graph.layout)],
            immediate_size: 0,
        });
        let pipes = [Projection::GateUp, Projection::Down].map(|projection| {
            let (name, gate) = match projection {
                Projection::GateUp => ("matrix_gate_up", 1.),
                Projection::Down => ("matrix_down", 0.),
            };
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("expert_tile"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("gate", gate)],
                    ..Default::default()
                },
                cache: None,
            })
        });
        if let Some(err) = cubecl::future::block_on(scope.pop()) {
            anyhow::bail!("creating expert matrix kernels: {err}");
        }
        Ok(pipes)
    }

    /// Give the compiler fixed offsets into each quantization block. Issuing the
    /// reads before the first workgroup barrier lets it reuse packed words
    /// and scales across the steps without changing accumulation order.
    fn tile_body(ahead: usize) -> String {
        use std::fmt::Write;
        let multiply = include_str!("kernels/expert_multiply.wgsl");
        #[cfg(test)]
        if ahead == 0 {
            return include_str!("kernels/expert_direct.wgsl").replace("MULTIPLY", multiply);
        }
        assert!(ahead.is_power_of_two() && ahead <= Self::STEPS);
        let mut body = format!(
            "let src=matrix_source[lane/4u]+lane%4u*4u;\nfor(var k=0u;k<width;k+={}u){{\n",
            ahead * 16
        );
        for i in 0..ahead {
            let off = i * 16;
            writeln!(
                body,
                "let input{i}=vec4h(activations(src+k+{off}u));
                let w{i}=fragment(slot,id.x,lane,k+{off}u);
                var v{i}:Fragment;
                if(!PAIRED){{v{i}=fragment(slot,id.x,lane+64u,k+{off}u);}}"
            )
            .unwrap();
        }
        for i in 0..ahead {
            writeln!(
                body,
                "for(var j=0u;j<4u;j++){{matrix_input[lane*4u+j]=input{i}[j];}}
                stage_fragment(lane,w{i});
                if(!PAIRED){{stage_fragment(lane+64u,v{i});}}
                {multiply}"
            )
            .unwrap();
        }
        body.push('}');
        body
    }

    pub fn run(&self, pass: &mut ComputePass<'_>, ops: &[Dispatch], tiles: &Tiles) {
        for (i, op) in ops.iter().enumerate() {
            if tiles.scalar != 0 {
                if let Some(scalar) = &self.scalar {
                    let (pipeline, columns) = &scalar[i];
                    op.run_expert_groups(pass, pipeline, tiles.scalar, *columns);
                } else {
                    op.run(pass, tiles.scalar, false);
                }
            }
            if tiles.pairs != 0 {
                op.run_matrix(pass, &self.paired[i], tiles.pairs);
            }
            let singles = tiles.count - tiles.pairs * 2;
            if singles != 0 {
                op.run_matrix(pass, &self.single[i], singles);
            }
        }
    }
}

#[cfg(test)]
mod decode_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen::{
        DEFAULT_DIR, PrefillKernel,
        device::{Builder, STRIDE},
        gguf::Checkpoint,
        gguf::Experts,
        profile::Profiler,
    };

    #[test]
    #[ignore = "times matrix work on resident Qwen4 weights on Vulkan"]
    fn time_matrix_tiles() -> Result<()> {
        use super::super::profile::Stage;
        let graph = DeviceGraph::new(PrefillKernel::Matrix.gpu()?);
        let mut timer = Profiler::new(&graph.device, &graph.queue, true);
        assert!(timer.has_gpu_timers());
        let checkpoint = Checkpoint::open(std::path::Path::new(DEFAULT_DIR))?;
        let experts = Experts::load(&checkpoint, 21)?;
        let mut bytes = vec![];
        const N: usize = 128;
        for id in 0..N {
            for part in experts.parts(id) {
                bytes.extend_from_slice(part);
            }
        }
        let pool = graph.upload("resident experts", &bytes);
        let mut builder = Builder {
            graph: &graph,
            checkpoint: &checkpoint,
            state: &graph.dummy,
            prefix: String::new(),
            ops: vec![],
        };
        builder.dispatch("expert_gate_up", 512, Some(&pool), [0; 4]);
        builder.dispatch("expert_down", 2048, Some(&pool), [0; 4]);
        for t in 0..N * 32 / TOP {
            graph.write(t * STRIDE + 25600, &[0.04; 2048]);
        }
        for rows in [32, 16] {
            let mut jobs = (0..N * rows)
                .map(|i| [i as f32, (i / rows) as f32, 0.125])
                .collect();
            let plan = Tiles::pack(&mut jobs, true);
            plan.upload(&graph, &jobs);
            let mut variants = vec![];
            for ahead in [0, 4, 8, 16] {
                variants.push((
                    ahead,
                    Matrices::compile_shape(&graph, rows, 16, "LOGITS", ahead)?,
                    vec![],
                    vec![],
                ));
            }
            for round in 0..13 {
                for (_, pipes, gate, down) in &mut variants {
                    timer.begin();
                    let mut encoder = graph.encoder();
                    for (i, op) in builder.ops.iter().enumerate() {
                        let stage = if i == 0 { Stage::Routed } else { Stage::Shared };
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            timestamp_writes: timer.timestamps(stage),
                            ..Default::default()
                        });
                        op.run_matrix(&mut pass, &pipes[i], N);
                    }
                    graph.read(encoder, 64096, STRIDE, 8, 1, &mut timer)?;
                    let stats = timer.stats.gpu.as_ref().unwrap();
                    if round >= 2 {
                        gate.push(stats.routed_experts_ms);
                        down.push(stats.shared_and_combine_ms);
                    }
                }
                variants.rotate_left(1);
            }
            for (ahead, _, mut gate, mut down) in variants {
                gate.sort_by(f64::total_cmp);
                down.sort_by(f64::total_cmp);
                eprintln!(
                    "rows={rows} ahead={ahead} gate {:.4} down {:.4} ms",
                    gate[5], down[5]
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a compatible Vulkan adapter and Qwen4 GGUF"]
    fn matrix_expert_parity() -> Result<()> {
        let graph = DeviceGraph::with_short_windows(PrefillKernel::Matrix.gpu()?, true);
        eprintln!("fixed wave32 = {}", graph.fixed_wave32);
        let pipes = Matrices::compile(&graph)?;
        let direct = Matrices::direct(&graph)?;
        let legacy = pipes.legacy(&graph)?;
        let checkpoint = Checkpoint::open(std::path::Path::new(DEFAULT_DIR))?;
        let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
        const MIX: usize = 25600;
        const PARTS: usize = 64096;
        const WIDTH: usize = 2048;
        let mut seed = 1024u32;
        for t in 0..34 {
            let row = (0..WIDTH)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32 / 8388608.) - 1.
                })
                .collect::<Vec<_>>();
            graph.write(t * STRIDE + MIX, &row);
        }
        for layer in [0, 21, 39] {
            let experts = Experts::load(&checkpoint, layer)?;
            let mut bytes = vec![];
            for id in [0, 255, 92, 4, 32, 101] {
                for part in experts.parts(id) {
                    bytes.extend_from_slice(part);
                }
            }
            let pool = graph.upload("expert tile weights", &bytes);
            let mut builder = Builder {
                graph: &graph,
                checkpoint: &checkpoint,
                state: &graph.dummy,
                prefix: String::new(),
                ops: vec![],
            };
            builder.dispatch("expert_gate_up", 512, Some(&pool), [0; 4]);
            builder.dispatch("expert_down", 2048, Some(&pool), [0; 4]);
            let mut jobs = vec![];
            let mut used = [false; 34 * TOP];
            for t in 0..33 {
                for (slot, len) in [1, 7, 8, 16, 17, 33].into_iter().enumerate() {
                    if t < len {
                        let i = t * TOP + (slot + t) % TOP;
                        used[i] = true;
                        jobs.push([i as f32, slot as f32, 1. / (slot + 1) as f32]);
                    }
                }
            }
            let mut execute = |matrix: Option<(&Matrices, bool)>| -> Result<Vec<f32>> {
                let mut jobs = jobs.clone();
                let mut encoder = graph.encoder();
                let mut pass = encoder.begin_compute_pass(&Default::default());
                if let Some((pipes, pair)) = matrix {
                    let plan = Tiles::pack(&mut jobs, pair);
                    plan.upload(&graph, &jobs);
                    pipes.run(&mut pass, &builder.ops, &plan);
                } else {
                    graph.write(JOBS, bytemuck::cast_slice(&jobs));
                    for op in &builder.ops {
                        op.run(&mut pass, jobs.len(), false);
                    }
                }
                drop(pass);
                for t in 0..34 {
                    graph.write(t * STRIDE + PARTS, &[f32::NAN; TOP * WIDTH]);
                }
                graph.read(encoder, PARTS, STRIDE, TOP * WIDTH, 34, &mut profiler)
            };
            let expected = execute(None)?;
            let prior = execute(Some((&legacy, false)))?;
            let reference = execute(Some((&direct, true)))?;
            let actual = execute(Some((&pipes, true)))?;
            assert!(
                reference
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "read-ahead changed expert outputs on layer {layer}"
            );
            assert!(
                prior
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "paired tiles changed expert outputs on layer {layer}"
            );
            let mut worst = 0f64;
            for (i, (a, b)) in expected
                .chunks_exact(WIDTH)
                .zip(actual.chunks_exact(WIDTH))
                .enumerate()
            {
                if !used[i] {
                    assert!(b.iter().all(|v| v.is_nan()), "overwrote inactive job {i}");
                    continue;
                }
                assert!(a.iter().chain(b).all(|v| v.is_finite()), "invalid job {i}");
                let err = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| f64::from(x - y).powi(2))
                    .sum::<f64>();
                let norm = a.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                let relative = (err / norm).sqrt();
                assert!(
                    relative < 0.003,
                    "layer {layer} job {i} relative L2 {relative}"
                );
                worst = worst.max(relative);
            }
            eprintln!("expert matrices layer {layer}, worst relative L2 {worst}");
        }
        Ok(())
    }

    #[test]
    fn padding_cannot_overwrite_draft_features() {
        let mut jobs: Vec<_> = (0..MAX_PREFILL * TOP)
            .map(|i| [i as f32, (i % EXPERTS) as f32, 0.125])
            .collect();
        let plan = Tiles::pack(&mut jobs, true);
        assert_eq!(plan.count, 2 * EXPERTS);
        assert_eq!(plan.pairs, EXPERTS);
        assert_eq!(plan.scalar, 0);
        assert!(JOBS + jobs.len() * 3 > super::super::draft::CAPTURE as usize);
        assert!(jobs.len() * 3 <= VOCAB);
    }

    #[test]
    fn tiles_preserve_assignments_and_probabilities() {
        for sizes in [
            [1, 7, 2, 3],
            [7, 8, 16, 17],
            [16, 32, 48, 64],
            [768, 767, 63, 65],
        ] {
            let mut jobs = vec![];
            for t in 0..768 {
                for (slot, &len) in sizes.iter().enumerate() {
                    if t < len {
                        jobs.push([(t * TOP + slot) as f32, slot as f32, 1. / (slot + 1) as f32]);
                    }
                }
            }
            let expected = jobs.clone();
            let plan = Tiles::pack(&mut jobs, true);
            for tile in
                jobs[plan.scalar..plan.scalar + plan.pairs * 2 * ROWS].chunks_exact(2 * ROWS)
            {
                assert_eq!(tile[0][1], tile[ROWS][1]);
                assert!(tile[ROWS][0] >= 0.);
            }
            assert_eq!(
                plan.scalar,
                sizes.iter().filter(|&&n| n < MIN_ROWS).sum::<usize>()
            );
            assert_eq!(plan.rows + plan.scalar, expected.len());
            assert_eq!(jobs.len(), plan.scalar + plan.count * ROWS);
            for tile in jobs[plan.scalar..].chunks_exact(ROWS) {
                assert!(tile[0][0] >= 0.);
                let used = tile.iter().take_while(|j| j[0] >= 0.).count();
                assert!(tile[..used].iter().all(|j| j[1] == tile[0][1]));
                assert!(tile[used..].iter().all(|j| j[0] == -1.));
            }
            jobs.retain(|j| j[0] >= 0.);
            jobs.sort_by_key(|j| j[0] as u32);
            assert_eq!(jobs, expected);
        }
    }
}
