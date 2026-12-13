//! Optional dense projections for large prompt batches. All modes leave
//! decode, routing, expert weights, the output head and KV storage alone.
use super::{Engine, device::DeviceGraph, gguf};
use crate::gpu::Gpu;
use anyhow::{Result, ensure};
use wgpu::{ComputePipeline, Features};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrefillKernel {
    #[default]
    Standard,
    Tiled,
    F16,
    Matrix,
}

impl std::str::FromStr for PrefillKernel {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "standard" => Ok(Self::Standard),
            "tiled" => Ok(Self::Tiled),
            "f16" => Ok(Self::F16),
            "matrix" => Ok(Self::Matrix),
            _ => anyhow::bail!("expected --prefill-kernel standard|tiled|f16|matrix"),
        }
    }
}

pub(super) const TILE: usize = 32;
/// Small batches may spend more time padding tiles than reusing weights.
pub(super) const MIN_ROWS: usize = 64;
pub(super) fn eligible(rows: usize, config: [u32; 4], logits: usize) -> bool {
    let [_, dst, cols, kind] = config;
    (dst as usize) < logits
        && rows.is_multiple_of(TILE)
        && cols.is_multiple_of(TILE as u32)
        && matches!(kind, gguf::Q8 | gguf::BF16)
}

impl PrefillKernel {
    pub(super) fn gpu(self) -> Result<&'static Gpu> {
        let gpu = Gpu::open_for_prefill(self == Self::Matrix);
        if self == Self::Matrix {
            ensure!(
                gpu.matrix_prefill_supported(),
                "no compatible 16×16×16 FP16/FP32 matrix shape and subgroup configuration on this adapter"
            );
        }
        self.check(gpu.raw_device.features())?;
        Ok(gpu)
    }

    fn check(self, features: Features) -> Result<()> {
        if matches!(self, Self::F16 | Self::Matrix) {
            ensure!(
                features.contains(Features::SHADER_F16),
                "this device does not support FP16 shaders"
            );
        }
        if self == Self::Matrix {
            ensure!(
                features.contains(Features::EXPERIMENTAL_COOPERATIVE_MATRIX | Features::SUBGROUP),
                "matrix prefill requires 16x16x16 FP16 inputs, FP32 accumulation, 32/64-lane subgroups and a fresh process with CUBECL_WGPU_DEFAULT_DEVICE unset"
            );
        }
        Ok(())
    }

    pub(super) fn compile(self, graph: &DeviceGraph) -> Result<Option<ComputePipeline>> {
        self.check(graph.device.features())?;
        let portable = include_str!("kernels/prefill.wgsl");
        let (extensions, scalar, name, projection) = match self {
            Self::Standard => return Ok(None),
            Self::Tiled => ("", "f32", "project_tiled", portable),
            Self::F16 => ("enable f16;", "f16", "project_tiled", portable),
            Self::Matrix => (
                "enable f16;\nenable wgpu_cooperative_matrix;",
                "f16",
                "project_matrix",
                include_str!("kernels/matrix.wgsl"),
            ),
        };
        let core = concat!(
            include_str!("kernels/common.wgsl"),
            "\n",
            include_str!("kernels/core.wgsl")
        );
        let tile = include_str!("kernels/tile.wgsl");
        let source = format!("{extensions}\n{core}\n{tile}\n{projection}")
            .replace("TILE_SCALAR", scalar)
            .replace("LOGIT_OFFSET", &graph.logits.to_string())
            .replace("JOB_OFFSET", &super::device::JOBS.to_string());
        let device = &graph.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(name),
            bind_group_layouts: &[Some(&graph.layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(name),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(err) = cubecl::future::block_on(scope.pop()) {
            anyhow::bail!("creating {self:?} prefill pipeline: {err}");
        }
        Ok(Some(pipeline))
    }
}

impl Engine {
    pub fn prefill_kernel(&self) -> PrefillKernel {
        self.prefill_kernel
    }

    pub(super) fn use_prefill(&mut self, mode: PrefillKernel, pipeline: Option<&ComputePipeline>) {
        for layer in &mut self.layers {
            layer.select_prefill(pipeline);
        }
        // An existing recurrent cursor may have been computed at another precision.
        self.sessions.clear();
        self.prefill_kernel = mode;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::{device::*, gguf::Checkpoint, profile::Profiler};
    #[test]
    #[ignore = "requires Vulkan; set MOE_TEST_MATRIX=1 to try the experimental kernel in a separate process"]
    fn projection_parity() -> Result<()> {
        check_projections(std::env::var("MOE_TEST_MATRIX").as_deref() == Ok("1"))
    }

    // Always exercise the cooperative path here, even when the adapter also
    // advertises support for ordinary FP16 shaders.
    #[test]
    #[ignore = "requires a fresh Vulkan process with 16x16x16 FP16 cooperative matrices"]
    fn cooperative_projections() -> Result<()> {
        check_projections(true)
    }

    fn check_projections(matrix: bool) -> Result<()> {
        let gpu = Gpu::open_for_prefill(matrix);
        let graph = DeviceGraph::new(gpu);
        let mut modes = vec![PrefillKernel::Tiled];
        if gpu.shader_f16() {
            modes.push(PrefillKernel::F16);
        }
        if matrix {
            PrefillKernel::Matrix.gpu()?;
            modes.push(PrefillKernel::Matrix);
        }
        let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
        let mut seed = 42u32;
        let mut value = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216. - 0.5
        };
        let checkpoint = Checkpoint::default();
        let state = storage(&graph.device, "unused", 4);
        for mode in modes {
            eprintln!("Compiling {mode:?}");
            let pipe = mode.compile(&graph)?.unwrap();
            for kind in [gguf::Q8, gguf::BF16] {
                const ROWS: usize = 96;
                const WIDTH: usize = 256;
                let mut bytes = vec![];
                if kind == gguf::BF16 {
                    for _ in 0..ROWS * WIDTH {
                        bytes.extend(half::bf16::from_f32(value()).to_le_bytes());
                    }
                } else {
                    for _ in 0..ROWS * WIDTH / 32 {
                        bytes.extend(half::f16::from_f32(0.008 * value().abs()).to_le_bytes());
                        bytes.extend((0..32).map(|_| (value() * 255.) as i8 as u8));
                    }
                }
                let weights = graph.upload("test matrix", &bytes);
                let mut b = Builder {
                    graph: &graph,
                    checkpoint: &checkpoint,
                    state: &state,
                    prefix: String::new(),
                    ops: vec![],
                };
                b.dispatch(
                    "project",
                    ROWS,
                    Some(&weights),
                    [512, 2048, WIDTH as u32, kind],
                );
                let mut op = b.ops.pop().unwrap();
                for n in [1, 8, 31, 32, 33, 63, 64, 65, 96, 97] {
                    graph.write(BATCH_INFO, &[n as f32, 0.]);
                    for t in 0..n {
                        graph.write(
                            t * STRIDE + 512,
                            &(0..WIDTH).map(|_| value()).collect::<Vec<_>>(),
                        );
                    }
                    let mut run = |pipeline: Option<&wgpu::ComputePipeline>| -> Result<Vec<f32>> {
                        op.select_prefill(pipeline);
                        for t in 0..=n {
                            graph.write(t * STRIDE + 2048, &[f32::NAN; ROWS]);
                        }
                        let mut enc = graph.encoder();
                        {
                            let mut pass = enc.begin_compute_pass(&Default::default());
                            op.run(&mut pass, n, true);
                        }
                        let mut data = graph.read(enc, 2048, STRIDE, ROWS, n + 1, &mut profiler)?;
                        assert!(data.drain(n * ROWS..).all(|v| v.is_nan()), "tail overwrite");
                        Ok(data)
                    };
                    let expected = run(None)?;
                    let actual = run(Some(&pipe))?;
                    let mut diff = 0.;
                    let mut norm = 0.;
                    for (a, b) in expected.iter().zip(&actual) {
                        assert!(a.is_finite() && b.is_finite());
                        diff += (a - b).powi(2);
                        norm += a * a;
                    }
                    let rel = (diff / norm).sqrt();
                    let tolerance = if mode == PrefillKernel::Tiled {
                        0.00001
                    } else {
                        0.001
                    };
                    assert!(rel < tolerance, "{mode:?} {kind} {n} rel error {rel}");
                    if n < MIN_ROWS {
                        assert_eq!(actual, expected);
                    }
                    if n == 97 {
                        eprintln!("{mode:?} kind={kind} n={n} relative L2 error={rel}");
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn projection_requirements() {
        assert!(eligible(512, [0, 256, 2048, gguf::Q8], 65536));
        assert!(!eligible(260, [0, 256, 8192, gguf::BF16], 65536));
        assert!(!eligible(512, [0, 65536, 2048, gguf::Q8], 65536));
        assert!(!eligible(256, [0, 0, 2048, gguf::F32], 65536));
        assert!(PrefillKernel::Standard.check(Features::empty()).is_ok());
        assert!(PrefillKernel::Tiled.check(Features::empty()).is_ok());
        assert!(PrefillKernel::F16.check(Features::empty()).is_err());
        assert!(PrefillKernel::Matrix.check(Features::SHADER_F16).is_err());
    }
}
