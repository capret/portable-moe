use std::{fs, path::Path};

use burn_tensor::TensorData;
use portable_moe::gpu::{Gpu, TokenTensor};
use portable_moe::{Expert, Q4Matrix};
use safetensors::{Dtype, SafeTensors};
use serde::Serialize;

use super::{CliResult, Generator, benchmark};

pub(super) const DEFAULT_SLICE: &str = "artifacts/qwen4-expert.safetensors";
const SOURCE: &str = "Qwen/Qwen4-35B-A3B";
const REVISION: &str = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
const WIDTH: usize = 2048;
const HIDDEN: usize = 512;

#[derive(Serialize)]
pub(super) struct Sample {
    source: &'static str,
    revision: &'static str,
    layer: usize,
    expert: usize,
    adapter: String,
    batch: usize,
    packed_bytes: usize,
    max_abs_error: f32,
    #[serde(flatten)]
    timing: benchmark::Latency,
}

fn load(path: &Path) -> CliResult<Expert> {
    let bytes = fs::read(path).map_err(|e| {
        format!(
            "{}: {e}. Use tools/fetch_qwen_expert.py to extract the expert.",
            path.display()
        )
    })?;
    let (_, metadata) = SafeTensors::read_metadata(&bytes)?;
    let tags = metadata
        .metadata()
        .as_ref()
        .ok_or("missing expert provenance")?;
    for (key, expected) in [
        ("source", SOURCE),
        ("revision", REVISION),
        ("layer", "0"),
        ("expert", "0"),
    ] {
        if tags.get(key).map(String::as_str) != Some(expected) {
            return Err(format!("unexpected {key} in Qwen expert metadata").into());
        }
    }
    let file = SafeTensors::deserialize(&bytes)?;
    let matrix = |name, rows, cols| -> CliResult<Q4Matrix> {
        let tensor = file.tensor(name)?;
        if tensor.dtype() != Dtype::BF16 || tensor.shape() != [rows, cols] {
            return Err(format!("invalid {name} projection").into());
        }
        let dense: Vec<_> = tensor
            .data()
            .chunks_exact(2)
            .map(|w| f32::from_bits(u32::from(u16::from_le_bytes([w[0], w[1]])) << 16))
            .collect();
        Ok(Q4Matrix::quantize(rows, cols, &dense)?)
    };
    Ok(Expert::new(
        matrix("gate", HIDDEN, WIDTH)?,
        matrix("up", HIDDEN, WIDTH)?,
        matrix("down", WIDTH, HIDDEN)?,
    )?)
}

pub(super) fn run(path: &Path, mut report: impl FnMut(Sample)) -> CliResult<()> {
    let expert = load(path)?;
    let gpu = Gpu::open();
    let resident = gpu.upload(&expert)?;
    let mut generator = Generator(0x17bf_99ab);
    for batch in [1, 8] {
        let values = generator.values(WIDTH * batch, 1.0);
        let expected = expert.reference(&values)?;
        let input = TokenTensor::from_data(TensorData::new(values, [batch, WIDTH]), gpu.device());
        let forward = || resident.forward(input.clone());
        let max_abs_error = benchmark::verify(forward()?, &expected)?;
        report(Sample {
            source: SOURCE,
            revision: REVISION,
            layer: 0,
            expert: 0,
            adapter: gpu.name().to_owned(),
            batch,
            packed_bytes: expert.packed_bytes(),
            max_abs_error,
            timing: benchmark::latency(gpu, forward)?,
        });
    }
    Ok(())
}
