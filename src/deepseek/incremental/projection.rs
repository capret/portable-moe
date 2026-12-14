//! Shared matrix layouts for single-threaded CPU and paced wgpu projections.
//! Chunk only along whole output tiles, leaving every dot product intact.
use super::super::{
    WIDTH, compression,
    device::{CHUNK, Chunk, Device, Key},
    math::{self, bf},
    weights::Weights,
};
use anyhow::{Result, ensure};
use safetensors::Dtype;
use std::sync::LazyLock;

static FP8: LazyLock<[f64; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| f64::from(math::fp8(i as u8))));
static FP4: LazyLock<[[f64; 2]; 256]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        [
            f64::from(compression::decode((i & 15) as u8)),
            f64::from(compression::decode((i >> 4) as u8)),
        ]
    })
});

fn dot<const LOW: bool>(w: &[u8], s: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0f64;
    let fp4 = &*FP4;
    let fp8 = &*FP8;
    for ((block, input), &exponent) in w
        .chunks_exact(if LOW { 16 } else { 32 })
        .zip(x.chunks_exact(32))
        .zip(s)
    {
        let mut partial = 0f64;
        if LOW {
            for (&byte, pair) in block.iter().zip(input.chunks_exact(2)) {
                let [lo, hi] = fp4[byte as usize];
                partial += lo * f64::from(pair[0]) + hi * f64::from(pair[1]);
            }
        } else {
            for (&byte, &v) in block.iter().zip(input) {
                partial += fp8[byte as usize] * f64::from(v);
            }
        }
        let scale = f64::from_bits((u64::from(exponent) + 896) << 52);
        sum += partial * scale;
    }
    bf(sum as f32)
}

#[derive(Clone, Copy)]
pub(super) struct Compute<'a>(pub(super) Option<&'a Device>);

impl Compute<'_> {
    pub(super) const CPU: Self = Self(None);

    // Callers quantize inputs once, including when several projections share them.
    pub(super) fn packed(
        self,
        w: &Weights<'_>,
        name: &str,
        x: &[f32],
        rows: usize,
        groups: usize,
        routed: bool,
    ) -> Result<Vec<f32>> {
        let cols = x.len() / groups;
        ensure!(
            cols.is_multiple_of(32) && x.len() == cols * groups && rows.is_multiple_of(groups),
            "invalid grouped projection"
        );
        let (data, scales) = w.packed_bytes(name, [rows, cols], routed)?;
        let stride = if routed { cols / 2 } else { cols };
        let tile = if routed { 1 } else { 32 };
        let mut out = Vec::with_capacity(rows);
        if let Some(dev) = self.0 {
            let per_group = rows / groups;
            ensure!(per_group.is_multiple_of(tile), "unaligned projection group");
            for (group, input) in x.chunks_exact(cols).enumerate() {
                let chunks = (0..per_group).step_by(CHUNK).map(|start| {
                    let count = CHUNK.min(per_group - start);
                    let first = group * per_group + start;
                    Chunk {
                        key: Key {
                            layer: Some(w.layer),
                            name: name.into(),
                            first,
                            shape: [count, cols],
                            bits: if routed { 4 } else { 8 },
                        },
                        data: &data[first * stride..][..count * stride],
                        scales: Some(
                            &scales[first / tile * (cols / 32)..][..count / tile * (cols / 32)],
                        ),
                    }
                });
                out.extend(dev.project_chunks(input, chunks)?.into_iter().map(bf));
            }
            return Ok(out);
        }
        for (row, raw) in data.chunks_exact(stride).enumerate() {
            let group = row / (rows / groups);
            let input = &x[group * cols..][..cols];
            let scale = &scales[row / tile * (cols / 32)..][..cols / 32];
            out.push(if routed {
                dot::<true>(raw, scale, input)
            } else {
                dot::<false>(raw, scale, input)
            });
        }
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "nonfinite result in {name}"
        );
        Ok(out)
    }

    pub(super) fn dense(
        self,
        w: &Weights<'_>,
        name: &str,
        x: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        let raw = w.bytes(name, &[rows, x.len()], Dtype::BF16)?;
        if let Some(dev) = self.0 {
            return dev.project_bf16(Some(w.layer), name, raw, x);
        }
        Ok(raw
            .chunks_exact(x.len() * 2)
            .map(|row| {
                row.chunks_exact(2)
                    .zip(x)
                    .map(|(bytes, &v)| {
                        let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
                        f64::from(f32::from_bits(u32::from(bits) << 16)) * f64::from(v)
                    })
                    .sum::<f64>() as f32
            })
            .collect())
    }

    pub(super) fn mixing(
        self,
        w: &Weights<'_>,
        part: &str,
        x: &[f32],
    ) -> Result<math::Coefficients> {
        if let Some(dev) = self.0 {
            return math::Mixing::load(dev, w, part)?.compute(dev, x);
        }
        let raw = w.bytes(&format!("hc_{part}_fn"), &[24, 4 * WIDTH], Dtype::F32)?;
        let dot: Vec<_> = raw
            .chunks_exact(4 * x.len())
            .map(|row| {
                row.chunks_exact(4)
                    .zip(x)
                    .map(|(bytes, &v)| {
                        f64::from(f32::from_le_bytes(bytes.try_into().unwrap())) * f64::from(v)
                    })
                    .sum::<f64>()
            })
            .collect();
        Ok(math::coefficients(
            x,
            &dot,
            &w.floats(&format!("hc_{part}_scale"), 3)?,
            &w.floats(&format!("hc_{part}_base"), 24)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nibble_order_and_scale_boundaries() {
        let mut x = [0.; 64];
        x[0] = 1.;
        x[1] = 2.;
        x[32] = 4.;
        let mut bytes = [0u8; 32];
        bytes[0] = 0xc2; // 1, -2
        bytes[16] = 0x01; // 0.5
        assert_eq!(dot::<true>(&bytes, &[127, 128], &x), 1.);
        let mut fp8 = [0u8; 64];
        fp8[0] = 0x38;
        fp8[1] = 0xc0;
        fp8[32] = 0x30;
        assert_eq!(dot::<false>(&fp8, &[127, 128], &x), 1.);
    }
}
