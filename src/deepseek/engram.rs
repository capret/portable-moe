//! Text Engram at blocks 1 and 14. Only the selected FP8 rows are touched, even
//! when the embedding table is mapped from the original 101 GB shard.
use super::{
    WIDTH,
    device::{Device, Matrix},
    math::{bf, exp32, fp8, project, quantize},
    weights::Weights,
};
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path};

// Both tables use the same compressed vocabulary. Each layer gets
// its own PCG64 seed (10007 * layer) and the next 24 unused primes
// above 16 million. The fixture builder derives them independently.
pub struct Layout {
    pub shard: &'static str,
    factors: [u64; 4],
    buckets: [u64; 24],
}

pub fn layout(layer: usize) -> Option<&'static Layout> {
    match layer {
        1 => Some(&Layout {
            shard: "model-00047-of-00048.safetensors",
            factors: [
                76632096046245,
                4839876093313,
                35959672319349,
                73987337458391,
            ],
            buckets: [
                16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
                16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
                16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
            ],
        }),
        14 => Some(&Layout {
            shard: "model-00048-of-00048.safetensors",
            factors: [
                67716810739261,
                51510806800915,
                30921347202721,
                82619226485591,
            ],
            buckets: [
                16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
                16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
                16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
            ],
        }),
        _ => None,
    }
}

impl Layout {
    pub fn row_count(&self) -> usize {
        self.buckets.iter().sum::<u64>() as usize
    }

    pub(super) fn rows(&self, tokens: &[u32], pad: u32) -> [usize; 24] {
        let mut history = tokens.iter().rev().copied().chain(std::iter::repeat(pad));
        let mut hash = u64::from(history.next().unwrap()) * self.factors[0];
        let mut offset = 0;
        std::array::from_fn(|i| {
            if i % 8 == 0 {
                hash ^= u64::from(history.next().unwrap()) * self.factors[1 + i / 8];
            }
            let row = offset + hash % self.buckets[i];
            offset += self.buckets[i];
            row as usize
        })
    }
}

pub struct Engram<'a> {
    table: Weights<'a>,
    layout: &'static Layout,
    compressed: Vec<u32>,
    pad: u32,
    projection: Vec<Matrix>,
    scale: Vec<f32>,
}

impl<'a> Engram<'a> {
    pub fn load(dev: &Device, root: &Path, table: Weights<'a>, tokens: &[u32]) -> Result<Self> {
        let (compressed, pad) = token_ids(root, tokens)?;
        Ok(Self {
            layout: layout(table.layer).context("unknown Engram layer")?,
            scale: table.engram_weights()?,
            projection: table.engram_projection(dev)?,
            table,
            pad,
            compressed,
        })
    }

    pub fn apply(&self, dev: &Device, pos: usize, streams: &[f32]) -> Result<Vec<f32>> {
        let input = gather(
            &self.table,
            self.layout.rows(&self.compressed[..=pos], self.pad),
        )?;
        let value = project(dev, &self.projection[4], &input)?;
        combine(streams, &self.scale, &value, |i| {
            project(dev, &self.projection[i], &input)
        })
    }
}

pub(super) fn token_ids(root: &Path, tokens: &[u32]) -> Result<(Vec<u32>, u32)> {
    let map = fs::read(root.join("engram-map.bin"))
        .context("missing Engram token map, run tools/fetch_deepseek_block.py")?;
    ensure!(map.len() == 129280 * 4, "invalid Engram token map length");
    let id = |i: u32| -> Result<u32> {
        ensure!(i < 129280, "invalid Engram input token");
        let v = u32::from_le_bytes(map[i as usize * 4..][..4].try_into().unwrap());
        ensure!(v < 99092, "invalid compressed token");
        Ok(v)
    };
    Ok((
        tokens.iter().copied().map(id).collect::<Result<_>>()?,
        id(2)?,
    ))
}

pub(super) fn gather(table: &Weights<'_>, rows: [usize; 24]) -> Result<Vec<f32>> {
    let mut input = Vec::with_capacity(24 * 256);
    for index in rows {
        let raw = table.engram_row(index, false)?;
        let scales = table.engram_row(index, true)?;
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
    Ok(input)
}

// Engram.forward forms each mean square in FP32 before multiplying
// reciprocal standard deviations. A wide RMS, as in the block norms,
// can move the sigmoid enough to round a different residual to BF16.
fn gate_inv_rms(values: &[f32]) -> f32 {
    fn squares(x: &[f32]) -> f32 {
        if x.len() > 128 {
            let (left, right) = x.split_at(x.len() / 2);
            return squares(left) + squares(right);
        }
        // Independent lanes bound the length of each serial sum.
        let mut lanes = [0f32; 8];
        for (i, &v) in x.iter().enumerate() {
            lanes[i % 8] += v * v;
        }
        let [a, b, c, d, e, f, g, h] = lanes;
        ((a + b) + (c + d)) + ((e + f) + (g + h))
    }
    (squares(values) / (values.len() as f32) + 1e-20)
        .sqrt()
        .recip()
}

pub(super) fn combine(
    streams: &[f32],
    scale: &[f32],
    value: &[f32],
    mut key_for: impl FnMut(usize) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let mut updated = Vec::with_capacity(4 * WIDTH);
    for (i, stream) in streams.chunks_exact(WIDTH).enumerate() {
        let key = key_for(i)?;
        // Accumulate the signed products in a wider register. A
        // serial f32 reduction can perturb an entire residual stream.
        let dot = (0..WIDTH)
            .map(|j| f64::from(stream[j] * scale[i * WIDTH + j] * key[j]))
            .sum::<f64>() as f32
            * (gate_inv_rms(stream) * gate_inv_rms(&key))
            * (WIDTH as f32).sqrt().recip();
        let logit = dot.abs().max(1e-6).sqrt().copysign(dot);
        let gate = 1. / (1. + exp32(-logit));
        updated.extend(stream.iter().zip(value).map(|(x, v)| bf(x + gate * v)));
    }
    Ok(updated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_uses_pad_and_only_four_most_recent_tokens() {
        let table = layout(1).unwrap();
        assert_eq!(table.row_count(), 384006168);
        let first = table.rows(&[0], 2);
        assert_eq!(
            [first[0], first[8], first[23]],
            [5702652, 131476717, 380066193]
        );
        assert_eq!(first, table.rows(&[2, 2, 2, 0], 2));
        let ids = [88, 0, 15844, 1751, 3];
        assert_eq!(table.rows(&ids, 2), table.rows(&ids[1..], 2));
        assert_ne!(table.rows(&ids, 2), table.rows(&ids[2..], 2));
    }

    #[test]
    fn second_table_restarts_offsets_with_fresh_buckets() {
        let second = layout(14).unwrap();
        assert_eq!(second.row_count(), 384016682);
        assert!(second.buckets[0] > layout(1).unwrap().buckets[23]);
        for (tokens, expected) in [
            (&[0][..], [14361964, 132225184, 372375971]),
            (&[0, 15844, 1751, 3][..], [4771272, 136469052, 373133148]),
        ] {
            let ids = second.rows(tokens, 2);
            assert_eq!([ids[0], ids[8], ids[23]], expected);
            assert!(ids.windows(2).all(|a| a[0] < a[1]));
            assert!(ids[23] < second.row_count());
        }
        assert!(layout(13).is_none() && layout(15).is_none());
    }

    #[test]
    fn e4m3_boundaries() {
        assert_eq!(fp8(1), 1. / 512.);
        assert_eq!(fp8(8), 1. / 64.);
        assert_eq!(fp8(0xb8), -1.);
        assert_eq!(fp8(0x7e), 448.);
    }
}
