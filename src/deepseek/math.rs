//! Host-side activation rounding and four-stream hyper-connections.
use super::{
    WIDTH,
    device::{Device, Matrix},
    weights::Weights,
};
use anyhow::Result;
use half::bf16;
use safetensors::Dtype;

pub fn bf(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

pub fn norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let inv = inv_rms(x);
    x.iter().zip(weight).map(|(v, w)| bf(v * inv * w)).collect()
}

pub fn inv_rms(x: &[f32]) -> f32 {
    let mean = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / x.len() as f64;
    ((mean + 1e-20).sqrt().recip()) as f32
}

// The reference rounds each 32-element group to E4M3 with an E8M0
// power-of-two multiplier. Keep the rounded values in FP32 for WGSL.
pub fn quantize(x: &mut [f32]) {
    debug_assert!(x.len().is_multiple_of(32));
    for block in x.chunks_exact_mut(32) {
        let peak = block.iter().fold(1e-4f32, |a, b| a.max(b.abs()));
        let scale = 2f32.powi((peak / 448.).log2().ceil() as i32);
        for v in block {
            let normalized = (*v / scale).clamp(-448., 448.);
            // Three mantissa bits. Subnormals have a fixed 2^-9 step.
            let exp = ((normalized.abs().to_bits() >> 23) & 255).max(121);
            let step = f32::from_bits((exp - 3) << 23);
            *v = (normalized / step).round_ties_even() * step * scale;
        }
    }
}

pub fn project(dev: &Device, m: &Matrix, input: &[f32]) -> Result<Vec<f32>> {
    let mut y = dev.project(m, input)?;
    for v in &mut y {
        *v = bf(*v);
    }
    Ok(y)
}

pub fn rotate(heads: &mut [f32], pos: usize, inverse: bool) {
    for (i, freq) in (0..32).map(|i| (i, 10000f32.powf(-(i as f32) / 32.))) {
        let (s, c) = (pos as f32 * freq * if inverse { -1. } else { 1. }).sin_cos();
        for head in heads.chunks_exact_mut(512) {
            let j = 448 + i * 2;
            let (a, b) = (head[j], head[j + 1]);
            head[j] = bf(a * c - b * s);
            head[j + 1] = bf(a * s + b * c);
        }
    }
}

pub struct Mixing {
    projection: Matrix,
    scale: Vec<f32>,
    base: Vec<f32>,
}

pub struct Coefficients {
    pub pre: [f32; 4],
    post: [f32; 4],
    comb: [[f32; 4]; 4],
}

impl Mixing {
    pub fn load(dev: &Device, w: &Weights<'_>, key: &str) -> Result<Self> {
        Ok(Self {
            projection: w.unscaled(dev, &format!("hc_{key}_fn"), [24, 4 * WIDTH], Dtype::F32)?,
            scale: w.floats(&format!("hc_{key}_scale"), 3)?,
            base: w.floats(&format!("hc_{key}_base"), 24)?,
        })
    }
    pub fn compute(&self, dev: &Device, streams: &[f32]) -> Result<Coefficients> {
        let mut logits = dev.project(&self.projection, streams)?;
        let inv = inv_rms(streams);
        for (i, v) in logits.iter_mut().enumerate() {
            *v = *v * inv * self.scale[(i / 4).min(2)] + self.base[i];
        }
        Ok(Coefficients::from_logits(&logits))
    }
}

const EPS: f32 = 1e-6;
impl Coefficients {
    fn from_logits(x: &[f32]) -> Self {
        let sigmoid = |v: f32| 1. / (1. + (-v).exp());
        let pre = std::array::from_fn(|i| sigmoid(x[i]) + EPS);
        let post = std::array::from_fn(|i| 2. * sigmoid(x[4 + i]));
        let mut comb = [[0.; 4]; 4];
        for (row, scores) in comb.iter_mut().zip(x[8..].chunks_exact(4)) {
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p: [f32; 4] = std::array::from_fn(|i| (scores[i] - peak).exp());
            let sum: f32 = p.iter().sum();
            *row = p.map(|v| v / sum + EPS);
        }
        // Initial row softmax counts as the first row normalization.
        for step in 0..20 {
            if step != 0 {
                for row in &mut comb {
                    let sum = row.iter().sum::<f32>() + EPS;
                    *row = row.map(|v| v / sum);
                }
            }
            for col in 0..4 {
                let sum = comb.iter().map(|row| row[col]).sum::<f32>() + EPS;
                for row in &mut comb {
                    row[col] /= sum;
                }
            }
        }
        Self { pre, post, comb }
    }

    pub fn expand(&self, residual: &[f32], output: &[f32]) -> Vec<f32> {
        let mut streams = vec![0.; 4 * WIDTH];
        for (j, dst) in streams.chunks_exact_mut(WIDTH).enumerate() {
            for (i, v) in dst.iter_mut().enumerate() {
                let sum: f32 = (0..4)
                    .map(|k| self.comb[k][j] * residual[k * WIDTH + i])
                    .sum();
                *v = bf(sum + self.post[j] * output[i]);
            }
        }
        streams
    }
}

pub fn collapse(streams: &[f32], pre: [f32; 4]) -> Vec<f32> {
    (0..WIDTH)
        .map(|i| bf((0..4).map(|j| pre[j] * streams[j * WIDTH + i]).sum()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fp8_rounding_uses_even_ties_and_separate_group_scales() {
        let mut x = [0.; 64];
        x[..6].copy_from_slice(&[448., 1.0625, 1.1875, -1.1875, 1. / 1024., 3. / 1024.]);
        x[32] = 896.;
        x[33] = 3. / 1024.;
        quantize(&mut x);
        assert_eq!(&x[..6], &[448., 1., 1.25, -1.25, 0., 1. / 256.]);
        assert_eq!(x[33], 1. / 256.);
    }
    #[test]
    fn sinkhorn_keeps_rows_and_columns_normalized() {
        let m = Coefficients::from_logits(&std::array::from_fn::<_, 24, _>(|i| (i as f32).cos()));
        for i in 0..4 {
            assert!((m.comb[i].iter().sum::<f32>() - 1.).abs() < 2e-6);
            assert!((m.comb.iter().map(|r| r[i]).sum::<f32>() - 1.).abs() < 2e-6);
        }
    }
}
