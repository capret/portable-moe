//! Both the replay fixture and the original shards keep the published
//! Safetensors names and packing. The fixture slices embedding tables by row.
use super::{
    WIDTH,
    device::{Device, Matrix},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::{fs::File, path::Path};

pub const SOURCE: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1017";
pub const REVISION: &str = "08c8657f02291e11b6f6b63e0e16014f8e748518";
const EMBED: &str = "model-00002-of-00048.safetensors";
const ENGRAM: &str = "model-00047-of-00048.safetensors";

pub struct Source {
    block: Mmap,
    layer: usize,
    pub sliced: bool,
    engram: Option<Mmap>,
    embed: Option<Mmap>,
}

fn open(path: &Path) -> Result<Mmap> {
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
        let engram = (layer == 1)
            .then(|| {
                open(&root.join(if sliced {
                    "engram-1.safetensors"
                } else {
                    ENGRAM
                }))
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

fn bf16_values(bytes: &[u8]) -> Vec<f32> {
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
    fn read(bytes: &'a [u8], slice: bool, layer: usize) -> Result<Self> {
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

    fn bytes(&self, name: &str, shape: &[usize], dtype: Dtype) -> Result<&'a [u8]> {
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
        const ROWS: usize = 384006168;
        ensure!(index < ROWS, "invalid Engram row");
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
            let table = self.bytes(&format!("engram.embed.{key}"), &[ROWS, width], dtype)?;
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
        dev.upload(name, self.bytes(name, &[len], Dtype::F32)?)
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
        dev.matrix(name, shape, bits, self.bytes(name, &shape, dtype)?, None)
    }

    pub fn packed(
        &self,
        dev: &Device,
        name: &str,
        shape: [usize; 2],
        expert: bool,
    ) -> Result<Matrix> {
        let [rows, cols] = shape;
        let (bits, dtype, width, scale_rows) = if expert {
            (4, Dtype::I8, cols / 2, rows)
        } else {
            (8, Dtype::F8_E4M3, cols, rows / 32)
        };
        let weights = self.bytes(&format!("{name}.weight"), &[rows, width], dtype)?;
        let scales = self.bytes(
            &format!("{name}.scale"),
            &[scale_rows, cols / 32],
            Dtype::F8_E8M0,
        )?;
        ensure!(!scales.contains(&255), "NaN E8M0 scale in {name}");
        dev.matrix(name, shape, bits, weights, Some(scales))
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
