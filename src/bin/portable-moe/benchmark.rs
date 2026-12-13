use std::time::Instant;

use burn_tensor::{TensorData, activation::silu};
use portable_moe::gpu::{Gpu, TokenTensor};
use portable_moe::{Q4Matrix, Result};

use super::CliResult;

/// Standard Burn matrix multiplications, with the same numerical weights as Q4.
pub(super) struct DenseExpert {
    gate: TokenTensor,
    up: TokenTensor,
    down: TokenTensor,
}

impl DenseExpert {
    pub fn new(gpu: &Gpu, gate: &Q4Matrix, up: &Q4Matrix, down: &Q4Matrix) -> Self {
        let upload = |weights: &Q4Matrix| {
            let (rows, cols) = weights.shape();
            let dense = weights.dequantize();
            // Store a contiguous [in, out] right operand before timing matmul.
            let values: Vec<_> = (0..dense.len())
                .map(|i| dense[(i % rows) * cols + i / rows])
                .collect();
            TokenTensor::from_data(TensorData::new(values, [cols, rows]), gpu.device())
        };
        Self {
            gate: upload(gate),
            up: upload(up),
            down: upload(down),
        }
    }

    pub fn forward(&self, input: TokenTensor) -> TokenTensor {
        let gate = input.clone().matmul(self.gate.clone());
        let up = input.matmul(self.up.clone());
        (silu(gate) * up).matmul(self.down.clone())
    }
}

pub(super) fn verify(output: TokenTensor, expected: &[f32]) -> CliResult<f32> {
    let actual = output.try_into_data()?.into_vec::<f32>()?;
    if actual.len() != expected.len() {
        return Err("unexpected GPU output length".into());
    }
    let mut max_error = 0.0_f32;
    for (index, (&actual, &target)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - target).abs();
        if !error.is_finite() || error > 0.0001 + 0.0002 * target.abs() {
            return Err(format!("element={index} GPU={actual} reference={target}").into());
        }
        max_error = max_error.max(error);
    }
    Ok(max_error)
}

pub(super) fn measure(
    gpu: &Gpu,
    label: &str,
    forward: impl Fn() -> Result<TokenTensor>,
) -> Result<()> {
    let timing = latency(gpu, forward)?;
    println!(
        "         {label:<9} median={:.3} ms  p95={:.3} ms  samples={}",
        timing.median_ms, timing.p95_ms, timing.samples
    );
    Ok(())
}

#[derive(serde::Serialize)]
pub(super) struct Latency {
    pub median_ms: f64,
    pub p95_ms: f64,
    pub samples: usize,
}

pub(super) fn latency(gpu: &Gpu, forward: impl Fn() -> Result<TokenTensor>) -> Result<Latency> {
    const SAMPLES: usize = 25;
    for _ in 0..3 {
        std::hint::black_box(forward()?);
    }
    gpu.synchronize()?;
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let output = forward()?;
        gpu.synchronize()?;
        samples.push(start.elapsed());
        std::hint::black_box(output);
    }
    samples.sort_unstable();
    let median = samples[SAMPLES / 2].as_secs_f64() * 1e3;
    let p95 = samples[(SAMPLES * 95).div_ceil(100) - 1].as_secs_f64() * 1e3;
    Ok(Latency {
        median_ms: median,
        p95_ms: p95,
        samples: SAMPLES,
    })
}
