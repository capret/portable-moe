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

pub fn fp8(code: u8) -> f32 {
    let e = u32::from((code >> 3) & 15);
    let m = u32::from(code & 7);
    let v = if e == 0 {
        m as f32 / 512.
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20))
    };
    if code & 128 == 0 { v } else { -v }
}

// Evaluate transcendental functions with guard bits, then round at the
// model's FP32 operation boundaries. A one-ULP change here can flip a
// later BF16 tie and change the scale of a whole FP8 activation group.
pub fn exp32(x: f32) -> f32 {
    f64::from(x).exp() as f32
}

pub fn routing_score(logit: f32) -> f32 {
    let x = f64::from(logit);
    let softplus = (x.max(0.) + (-x.abs()).exp().ln_1p()) as f32;
    softplus.sqrt()
}

pub fn routing_weights(scores: [f32; 6]) -> [f32; 6] {
    // Gate.forward normalizes before applying route_scale. Folding the
    // scale into the reciprocal loses the rounding of the division.
    let total = scores.iter().sum::<f32>() + 1e-20;
    scores.map(|s| (s / total) * 1.5)
}

pub fn norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let inv = inv_rms(x);
    x.iter().zip(weight).map(|(v, w)| bf(v * inv * w)).collect()
}

pub fn inv_rms(x: &[f32]) -> f32 {
    wide_inv_rms(x) as f32
}

fn wide_inv_rms(x: &[f32]) -> f64 {
    let mean = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / x.len() as f64;
    (mean + 1e-20).sqrt().recip()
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

/// DeepSeek uses the base RoPE for local-only layers and YaRN for
/// every head (including index heads) in a compressed layer.
pub struct Rotary([f32; 32]);

impl Rotary {
    pub fn new(compressed: bool) -> Self {
        let base: f32 = if compressed { 160000. } else { 10000. };
        let boundary =
            |turns: f32| 32. * (65536. / (turns * std::f32::consts::TAU)).ln() / base.ln();
        let lo = boundary(32.).floor();
        let hi = boundary(1.).ceil();
        Self(std::array::from_fn(|i| {
            let f = base.powf(i as f32 / 32.).recip();
            if !compressed {
                return f;
            }
            let ramp = ((i as f32 - lo) / (hi - lo)).clamp(0., 1.);
            f * (1. - ramp + ramp / 16.)
        }))
    }

    pub fn factors(&self, pos: usize, inverse: bool) -> [[f32; 2]; 32] {
        let t = if inverse { -(pos as f32) } else { pos as f32 };
        self.0.map(|f| {
            let (s, c) = (t * f).sin_cos();
            [s, c]
        })
    }

    pub fn rotate<const D: usize>(&self, heads: &mut [f32], pos: usize, inverse: bool) {
        debug_assert!(D >= 64 && heads.len().is_multiple_of(D));
        for (i, [s, c]) in self.factors(pos, inverse).into_iter().enumerate() {
            for head in heads.chunks_exact_mut(D) {
                let j = D - 64 + i * 2;
                let (a, b) = (head[j], head[j + 1]);
                head[j] = bf(a * c - b * s);
                head[j + 1] = bf(a * s + b * c);
            }
        }
    }
}

pub struct Mixing {
    pub(super) projection: Matrix,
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
        let dot = dev.project_control(&self.projection, streams)?;
        Ok(self.finish(streams, &dot))
    }

    pub(super) fn finish(&self, streams: &[f32], dot: &[f64]) -> Coefficients {
        coefficients(streams, dot, &self.scale, &self.base)
    }
}

pub(super) fn coefficients(
    streams: &[f32],
    dot: &[f64],
    scale: &[f32],
    base: &[f32],
) -> Coefficients {
    let inv = wide_inv_rms(streams);
    let logits: [f32; 24] =
        std::array::from_fn(|i| (dot[i] * inv) as f32 * scale[(i / 4).min(2)] + base[i]);
    Coefficients::from_logits(&logits)
}

pub(super) fn activate_expert(gate: &mut [f32], up: &[f32], weight: f32) {
    for (g, &u) in gate.iter_mut().zip(up) {
        let a = g.min(10.);
        *g = bf(a / (1. + exp32(-a)) * u.clamp(-10., 10.) * weight);
    }
    quantize(gate);
}

const EPS: f32 = 1e-6;
impl Coefficients {
    fn from_logits(x: &[f32]) -> Self {
        let sigmoid = |v: f32| 1. / (1. + exp32(-v));
        let pre = std::array::from_fn(|i| sigmoid(x[i]) + EPS);
        let post = std::array::from_fn(|i| 2. * sigmoid(x[4 + i]));
        let mut comb = [[0.; 4]; 4];
        for (row, scores) in comb.iter_mut().zip(x[8..].chunks_exact(4)) {
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p: [f32; 4] = std::array::from_fn(|i| exp32(scores[i] - peak));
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

    pub fn packed(&self) -> [f32; 24] {
        let mut packed = [0.; 24];
        packed[..4].copy_from_slice(&self.pre);
        packed[4..8].copy_from_slice(&self.post);
        packed[8..].copy_from_slice(self.comb.as_flattened());
        packed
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
    fn router_normalizes_before_scaling() {
        let route = |logits: [f32; 6]| routing_weights(logits.map(routing_score));
        let p = route([
            5.2559395, -1.5109043, -1.5234767, -1.4752216, -1.4949062, -1.5097584,
        ]);
        assert_eq!(p[3], 0.15012145);
        assert_eq!(p[1], 0.14771654);
        assert_eq!(route([1000.; 6]), [0.25; 6]);
        assert!(
            route([-30., -12., 0., 2., 20., 1000.])
                .windows(2)
                .all(|p| p[0] < p[1])
        );
    }

    #[test]
    fn rms_applies_the_reciprocal_before_the_learned_weight() {
        let x = [0.88671875, -149. / 4096., 1.5625, 1.6796875];
        let weights = [1.90625, 3.921875, 2.21875, 0.84375];
        // Applying the weight first would round channel 3 to 1.15625.
        assert_eq!(norm(&x, &weights)[3], 1.1484375);
    }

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
