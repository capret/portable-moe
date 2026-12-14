//! Layer 1 text Engram. Only the selected FP8 rows are touched, even
//! when the embedding table is mapped from the original 101 GB shard.
use super::{
    WIDTH,
    device::{Device, Matrix},
    math::{bf, inv_rms, project, quantize},
    weights::Weights,
};
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path};

// Fixed by the checkpoint. Layer 1 uses PCG64 seed 10007, vocabulary
// size 99092, and the first 24 distinct primes above 16 million.
// tools/fetch_deepseek_block.py derives these independently.
const FACTORS: [u64; 4] = [
    76632096046245,
    4839876093313,
    35959672319349,
    73987337458391,
];
const BUCKETS: [u64; 24] = [
    16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189,
    16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321, 16000339, 16000381,
    16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
];

fn rows(tokens: &[u32], pad: u32) -> [usize; 24] {
    let mut history = tokens.iter().rev().copied().chain(std::iter::repeat(pad));
    let mut hash = u64::from(history.next().unwrap()) * FACTORS[0];
    let mut offset = 0;
    std::array::from_fn(|i| {
        if i % 8 == 0 {
            hash ^= u64::from(history.next().unwrap()) * FACTORS[1 + i / 8];
        }
        let row = offset + hash % BUCKETS[i];
        offset += BUCKETS[i];
        row as usize
    })
}

fn fp8(code: u8) -> f32 {
    let e = u32::from((code >> 3) & 15);
    let m = u32::from(code & 7);
    let v = if e == 0 {
        m as f32 / 512.
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20))
    };
    if code & 128 == 0 { v } else { -v }
}

pub struct Engram<'a> {
    table: Weights<'a>,
    compressed: Vec<u32>,
    pad: u32,
    projection: Vec<Matrix>,
    scale: Vec<f32>,
}

impl<'a> Engram<'a> {
    pub fn load(dev: &Device, root: &Path, table: Weights<'a>, tokens: &[u32]) -> Result<Self> {
        let map = fs::read(root.join("engram-map.bin"))
            .context("missing Engram token map, run tools/fetch_deepseek_block.py")?;
        ensure!(map.len() == 129280 * 4, "invalid Engram token map length");
        let id = |i: u32| -> Result<u32> {
            ensure!(i < 129280, "invalid Engram input token");
            let v = u32::from_le_bytes(map[i as usize * 4..][..4].try_into().unwrap());
            ensure!(v < 99092, "invalid compressed token");
            Ok(v)
        };
        Ok(Self {
            scale: table.engram_weights()?,
            projection: table.engram_projection(dev)?,
            table,
            pad: id(2)?,
            compressed: tokens.iter().copied().map(id).collect::<Result<_>>()?,
        })
    }

    pub fn apply(&self, dev: &Device, pos: usize, streams: &[f32]) -> Result<Vec<f32>> {
        let mut input = Vec::with_capacity(24 * 256);
        for index in rows(&self.compressed[..=pos], self.pad) {
            let raw = self.table.engram_row(index, false)?;
            let scales = self.table.engram_row(index, true)?;
            for (block, &s) in raw.chunks_exact(32).zip(scales) {
                ensure!(
                    s != 255 && block.iter().all(|&v| v & 127 != 127),
                    "NaN in Engram row {index}"
                );
                let scale = 2f32.powi(i32::from(s) - 127);
                input.extend(block.iter().map(|&v| bf(fp8(v) * scale)));
            }
        }
        quantize(&mut input);
        let value = project(dev, &self.projection[4], &input)?;
        let mut updated = Vec::with_capacity(4 * WIDTH);
        for (i, stream) in streams.chunks_exact(WIDTH).enumerate() {
            let key = project(dev, &self.projection[i], &input)?;
            let dot = (0..WIDTH)
                .map(|j| stream[j] * self.scale[i * WIDTH + j] * key[j])
                .sum::<f32>()
                * inv_rms(stream)
                * inv_rms(&key)
                / (WIDTH as f32).sqrt();
            let logit = dot.abs().max(1e-6).sqrt().copysign(dot);
            let gate = 1. / (1. + (-logit).exp());
            updated.extend(stream.iter().zip(&value).map(|(x, v)| bf(x + gate * v)));
        }
        Ok(updated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_uses_pad_and_only_four_most_recent_tokens() {
        assert_eq!(BUCKETS.iter().sum::<u64>(), 384006168);
        let first = rows(&[0], 2);
        assert_eq!(
            [first[0], first[8], first[23]],
            [5702652, 131476717, 380066193]
        );
        assert_eq!(first, rows(&[2, 2, 2, 0], 2));
        let ids = [88, 0, 15844, 1751, 3];
        assert_eq!(rows(&ids, 2), rows(&ids[1..], 2));
        assert_ne!(rows(&ids, 2), rows(&ids[2..], 2));
    }

    #[test]
    fn e4m3_boundaries() {
        assert_eq!(fp8(1), 1. / 512.);
        assert_eq!(fp8(8), 1. / 64.);
        assert_eq!(fp8(0xb8), -1.);
        assert_eq!(fp8(0x7e), 448.);
    }
}
