//! Both the replay fixture and the original shards keep the published
//! Safetensors names and packing. The fixture slices embedding tables by row.
use super::{
    WIDTH,
    device::{Device, Key, Matrix},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::{fs::File, path::Path};

pub const SOURCE: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1017";
pub const REVISION: &str = "08c8657f02291e11b6f6b63e0e16014f8e748518";
const EMBED: &str = "model-00002-of-00048.safetensors";

pub struct Source {
    block: Mmap,
    layer: usize,
    pub sliced: bool,
    engram: Option<Mmap>,
    embed: Option<Mmap>,
}

pub(super) fn open(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: read-only model files must remain immutable during inference.
    Ok(unsafe { Mmap::map(&file)? })
}

impl Source {
    pub fn open_at(root: &Path, layer: usize) -> Result<Self> {
        let slice = root.join(format!("block-{layer}.safetensors"));
        let sliced = slice.is_file();
        let block = if sliced {
            open(&slice)?
        } else {
            open(&root.join(format!("model-{:05}-of-00048.safetensors", 3 + layer)))?
        };
        let embed = (!sliced && layer == 0)
            .then(|| open(&root.join(EMBED)))
            .transpose()?;
        let engram = super::engram::layout(layer)
            .map(|layout| {
                let file = if sliced {
                    root.join(format!("engram-{layer}.safetensors"))
                } else {
                    root.join(layout.shard)
                };
                open(&file)
            })
            .transpose()?;
        Ok(Self {
            block,
            embed,
            layer,
            sliced,
            engram,
        })
    }

    pub fn weights(&self) -> Result<Weights<'_>> {
        Weights::read(&self.block, self.sliced, self.layer)
    }

    pub fn engram(&self) -> Result<Option<Weights<'_>>> {
        self.engram
            .as_ref()
            .map(|bytes| Weights::read(bytes, self.sliced, self.layer))
            .transpose()
    }

    pub fn embedding(&self, base: &Weights<'_>, token: u32) -> Result<Vec<f32>> {
        ensure!(token < 129280, "invalid token ID");
        let data = if let Some(bytes) = &self.embed {
            let file = SafeTensors::deserialize(bytes)?;
            let table = file.tensor("embed.weight")?;
            ensure!(
                table.dtype() == Dtype::BF16 && table.shape() == [129280, 5120],
                "invalid embedding table"
            );
            &table.data()[token as usize * 10240..][..10240]
        } else {
            let row = base
                .tensors
                .tensor(&format!("embed.{token}.weight"))
                .with_context(|| format!("embedding {token} is absent from the replay fixture"))?;
            ensure!(
                row.dtype() == Dtype::BF16 && row.shape() == [5120],
                "invalid embedding row"
            );
            row.data()
        };
        Ok(bf16_values(data))
    }
}

pub(super) fn bf16_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect()
}

pub struct Weights<'a> {
    tensors: SafeTensors<'a>,
    pub layer: usize,
    sliced: bool,
}
impl<'a> Weights<'a> {
    pub(super) fn read(bytes: &'a [u8], slice: bool, layer: usize) -> Result<Self> {
        if slice {
            let (_, metadata) = SafeTensors::read_metadata(bytes)?;
            let tags = metadata
                .metadata()
                .as_ref()
                .context("missing slice provenance")?;
            for (key, value) in [
                ("source", SOURCE),
                ("revision", REVISION),
                ("layer", layer.to_string().as_str()),
            ] {
                ensure!(
                    tags.get(key).map(String::as_str) == Some(value),
                    "invalid DeepSeek fixture {key}"
                );
            }
        }
        Ok(Self {
            tensors: SafeTensors::deserialize(bytes)?,
            layer,
            sliced: slice,
        })
    }

    pub(super) fn bytes(&self, name: &str, shape: &[usize], dtype: Dtype) -> Result<&'a [u8]> {
        let tensor = self
            .tensors
            .tensor(&format!("layers.{}.{name}", self.layer))?;
        ensure!(
            tensor.shape() == shape && tensor.dtype() == dtype,
            "unexpected {name} format {:?} {:?}",
            tensor.dtype(),
            tensor.shape()
        );
        Ok(tensor.data())
    }

    pub fn engram_row(&self, index: usize, scale: bool) -> Result<&'a [u8]> {
        let rows = super::engram::layout(self.layer)
            .context("unknown Engram layer")?
            .row_count();
        ensure!(index < rows, "invalid Engram row");
        let (key, width, dtype) = if scale {
            ("scale", 8, Dtype::F8_E8M0)
        } else {
            ("weight", 256, Dtype::F8_E4M3)
        };
        if self.sliced {
            self.bytes(&format!("engram.embed.{index}.{key}"), &[width], dtype)
                .with_context(|| {
                    format!("missing or invalid Engram row {index} in the replay fixture")
                })
        } else {
            let table = self.bytes(&format!("engram.embed.{key}"), &[rows, width], dtype)?;
            Ok(&table[index * width..][..width])
        }
    }

    pub fn engram_weights(&self) -> Result<Vec<f32>> {
        let load =
            |key| -> Result<_> { Ok(bf16_values(self.bytes(key, &[4, WIDTH], Dtype::BF16)?)) };
        let q = load("engram.q_weight")?;
        let k = load("engram.k_weight")?;
        Ok(q.into_iter().zip(k).map(|(a, b)| a * b).collect())
    }

    // The full WKV exceeds a 128 MiB storage binding. Split on whole
    // scale blocks, one matrix per stream plus the shared value.
    pub fn engram_projection(&self, dev: &Device) -> Result<Vec<Matrix>> {
        const COLS: usize = 24 * 256;
        let w = self.bytes("engram.wkv.weight", &[5 * WIDTH, COLS], Dtype::F8_E4M3)?;
        let s = self.bytes(
            "engram.wkv.scale",
            &[5 * WIDTH / 32, COLS / 32],
            Dtype::F8_E8M0,
        )?;
        ensure!(!s.contains(&255), "NaN scale in Engram projection");
        w.chunks_exact(WIDTH * COLS)
            .zip(s.chunks_exact(WIDTH * COLS / 1024))
            .map(|(w, s)| dev.matrix("engram.wkv", [WIDTH, COLS], 8, w, Some(s)))
            .collect()
    }

    pub fn norm(&self, name: &str, width: usize) -> Result<Vec<f32>> {
        Ok(bf16_values(self.bytes(name, &[width], Dtype::BF16)?))
    }

    pub fn floats(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        Ok(self
            .bytes(name, &[len], Dtype::F32)?
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect())
    }

    pub fn vector(&self, dev: &Device, name: &str, len: usize) -> Result<wgpu::Buffer> {
        Ok(dev
            .weight(
                Key {
                    layer: Some(self.layer),
                    name: name.into(),
                    first: 0,
                    shape: [1, len],
                    bits: 32,
                },
                self.bytes(name, &[len], Dtype::F32)?,
                None,
            )?
            .data)
    }

    pub fn unscaled(
        &self,
        dev: &Device,
        name: &str,
        shape: [usize; 2],
        dtype: Dtype,
    ) -> Result<Matrix> {
        let bits = match dtype {
            Dtype::BF16 => 16,
            Dtype::F32 => 32,
            _ => anyhow::bail!("unsupported {name} type"),
        };
        dev.weight(
            Key {
                layer: Some(self.layer),
                name: name.into(),
                first: 0,
                shape,
                bits,
            },
            self.bytes(name, &shape, dtype)?,
            None,
        )
    }

    pub fn packed(
        &self,
        dev: &Device,
        name: &str,
        shape: [usize; 2],
        expert: bool,
    ) -> Result<Matrix> {
        let (weights, scales) = self.packed_bytes(name, shape, expert)?;
        dev.matrix(
            name,
            shape,
            if expert { 4 } else { 8 },
            weights,
            Some(scales),
        )
    }

    pub(super) fn packed_bytes(
        &self,
        name: &str,
        shape: [usize; 2],
        expert: bool,
    ) -> Result<(&'a [u8], &'a [u8])> {
        let [rows, cols] = shape;
        let (dtype, width, scale_rows) = if expert {
            (Dtype::I8, cols / 2, rows)
        } else {
            (Dtype::F8_E4M3, cols, rows / 32)
        };
        let weights = self.bytes(&format!("{name}.weight"), &[rows, width], dtype)?;
        let scales = self.bytes(
            &format!("{name}.scale"),
            &[scale_rows, cols / 32],
            Dtype::F8_E8M0,
        )?;
        ensure!(!scales.contains(&255), "NaN E8M0 scale in {name}");
        Ok((weights, scales))
    }
}

pub struct Expert {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

impl Expert {
    // 32 E2M1 codes and one E8M0 scale in every routed block.
    pub const BYTES: u64 = 3 * 5120 * 2304 / 32 * 17;
    pub fn load(dev: &Device, w: &Weights<'_>, id: Option<usize>) -> Result<Self> {
        let name = match id {
            None => "ffn.shared_experts".to_owned(),
            Some(i) => format!("ffn.experts.{i}"),
        };
        let load = |key: &str, shape| w.packed(dev, &format!("{name}.{key}"), shape, id.is_some());
        Ok(Self {
            gate: load("w1", [2304, 5120])?,
            up: load("w3", [2304, 5120])?,
            down: load("w2", [5120, 2304])?,
        })
    }

    pub fn from_slice(dev: &Device, root: &Path, layer: usize, id: usize) -> Result<Self> {
        let bytes = open(&root.join(format!("expert-{layer}-{id}.safetensors")))
            .with_context(|| format!("missing routed expert {id} in block {layer}. Check the replay inputs and checkpoint files"))?;
        Self::load(dev, &Weights::read(&bytes, true, layer)?, Some(id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek::{DEFAULT_DIR, REPLAY};

    #[test]
    #[ignore = "Vulkan"]
    fn deepseek_signed_reduction_preserves_cancellation() -> Result<()> {
        let dev = Device::new()?;
        let mut row = vec![1f32; 4 * WIDTH];
        row[0] = 2f32.powi(28);
        row[1] = 0.;
        row[2] = -row[0];
        row[3] = -2.5;
        let expected = (row.len() - 4) as f64 - 2.5;
        let mut x = vec![1.; row.len()];
        let raw: Vec<_> = row.iter().copied().chain(row.iter().map(|v| -v)).collect();
        let m = dev.matrix(
            "signed cancellation",
            [2, row.len()],
            32,
            bytemuck::cast_slice(&raw),
            None,
        )?;
        assert_eq!(dev.project_control(&m, &x)?, [expected, -expected]);
        x.fill(0.);
        assert_eq!(dev.project_control(&m, &x)?, [0., 0.]);
        x[0] = 1.0001;
        assert!(dev.project_control(&m, &x).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan"]
    fn deepseek_packed_projection_preserves_small_terms() -> Result<()> {
        let dev = Device::new()?;
        let mut x = [0.; 64];
        for group in x.chunks_exact_mut(32) {
            group[..3].copy_from_slice(&[2f32.powi(28), 1., -2f32.powi(28)]);
        }
        x[33] = -0.5;
        for (bits, byte) in [(4, 0x22u8), (8, 0x38)] {
            // Both byte patterns decode to unit weights. Two groups
            // exercise the input offsets used in the attention output.
            let data = vec![byte; 64 * 32 * bits as usize / 8];
            let scales = vec![127; if bits == 4 { 64 } else { 4 }];
            let matrix = dev.matrix("packed cancellation", [64, 32], bits, &data, Some(&scales))?;
            let y = dev.project(&matrix, &x)?;
            assert_eq!(y[..32], [1.; 32]);
            assert_eq!(y[32..], [-0.5; 32]);
            assert!(dev.project(&matrix, &[1.0001; 32]).is_err());
            // The same halfway increment must round down on an even
            // mantissa and up on an odd one. Keep a sticky bit below it.
            let mut ties = [0.; 64];
            ties[..2].copy_from_slice(&[1., 2f32.powi(-24)]);
            ties[32..34].copy_from_slice(&[1., 3. * 2f32.powi(-24)]);
            let y = dev.project(&matrix, &ties)?;
            assert_eq!(y[0], 1.);
            assert_eq!(y[32], 1. + 2. * f32::EPSILON);
            ties[2] = 2f32.powi(-40);
            assert_eq!(dev.project(&matrix, &ties)?[0], 1. + f32::EPSILON);
        }
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan and the DeepSeek checkpoint slices"]
    fn deepseek_packed_projection_accuracy() -> Result<()> {
        use crate::deepseek::math::{fp8, quantize};
        let dev = Device::new()?;
        let root = Path::new(DEFAULT_DIR);
        let source = Source::open_at(root, 0)?;
        let w = source.weights()?;
        let bytes = open(&root.join("expert-0-250.safetensors"))?;
        let routed = Weights::read(&bytes, true, 0)?;
        let mut input = source.embedding(&w, REPLAY[1])?;
        quantize(&mut input);
        for (t, name, rows, cols, packed) in [
            (&w, "attn.wq_a", 1280, WIDTH, false),
            (&w, "ffn.shared_experts.w2", WIDTH, 2304, false),
            (&routed, "ffn.experts.250.w2", WIDTH, 2304, true),
        ] {
            let matrix = t.packed(&dev, name, [rows, cols], packed)?;
            let (width, dtype, tile) = if packed {
                (cols / 2, Dtype::I8, 1)
            } else {
                (cols, Dtype::F8_E4M3, 32)
            };
            let raw = t.bytes(&format!("{name}.weight"), &[rows, width], dtype)?;
            let scales = t.bytes(
                &format!("{name}.scale"),
                &[rows / tile, cols / 32],
                Dtype::F8_E8M0,
            )?;
            let x = &input[..cols];
            let plain = dev.project_plain(&matrix, x)?;
            let fixed = dev.project(&matrix, x)?;
            let (mut before, mut after, mut norm) = (0., 0., 0.);
            let mut rounded_differences = [0; 2];
            for row in 0..rows {
                let mut dot = 0f64;
                for (j, block) in x.chunks_exact(32).enumerate() {
                    let scale = 2f64.powi(i32::from(scales[row / tile * (cols / 32) + j]) - 127);
                    for (k, &value) in block.iter().enumerate() {
                        let offset = row * cols + j * 32 + k;
                        let weight = if packed {
                            let nibble = (raw[offset / 2] >> (4 * (offset % 2))) & 15;
                            let mag = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(nibble & 7) as usize];
                            if nibble < 8 { mag } else { -mag }
                        } else {
                            f64::from(fp8(raw[offset]))
                        };
                        dot += f64::from(value) * weight * scale;
                    }
                }
                before += (dot - f64::from(plain[row])).powi(2);
                after += (dot - f64::from(fixed[row])).powi(2);
                norm += dot * dot;
                rounded_differences[0] += usize::from(plain[row] != dot as f32);
                rounded_differences[1] += usize::from(fixed[row] != dot as f32);
            }
            let (before, after) = ((before / norm).sqrt(), (after / norm).sqrt());
            eprintln!(
                "{name} relative L2 vs FP64, ordinary {before:e}, fixed {after:e}, FP32 mismatches {rounded_differences:?}/{rows}"
            );
            assert!(after < 5e-8 && after <= before);
            assert_eq!(rounded_differences[1], 0);
        }
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan and the DeepSeek checkpoint slices"]
    fn deepseek_control_projection_accuracy() -> Result<()> {
        let dev = Device::new()?;
        let source = Source::open_at(Path::new(DEFAULT_DIR), 0)?;
        let w = source.weights()?;
        // Pin the inputs for both reductions. Later activations would
        // otherwise include errors from previous sublayers.
        for (name, rows, cols, dtype) in [
            ("hc_attn_fn", 24, 4 * WIDTH, Dtype::F32),
            ("hc_ffn_fn", 24, 4 * WIDTH, Dtype::F32),
            ("ffn.gate.weight", 384, WIDTH, Dtype::BF16),
        ] {
            let matrix = w.unscaled(&dev, name, [rows, cols], dtype)?;
            let raw = w.bytes(name, &[rows, cols], dtype)?;
            let weights = if dtype == Dtype::BF16 {
                bf16_values(raw)
            } else {
                raw.chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                    .collect()
            };
            let (mut baseline, mut accurate, mut norm) = (0., 0., 0.);
            for token in REPLAY {
                let x = source.embedding(&w, token)?.repeat(cols / WIDTH);
                let plain = dev.project(&matrix, &x)?;
                let control = dev.project_control(&matrix, &x)?;
                for (i, row) in weights.chunks_exact(cols).enumerate() {
                    let dot: f64 = row
                        .iter()
                        .zip(&x)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    baseline += (dot - f64::from(plain[i])).powi(2);
                    accurate += (dot - control[i]).powi(2);
                    norm += dot * dot;
                }
            }
            let before = (baseline / norm).sqrt();
            let after = (accurate / norm).sqrt();
            eprintln!("{name} relative L2 vs FP64, ordinary {before:e}, fixed point {after:e}");
            assert!(
                after < 1e-8 && after <= before,
                "{name} relative L2 {after:e}"
            );
        }
        Ok(())
    }
}
