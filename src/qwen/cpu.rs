//! CPU side of hybrid decode. Operate directly on the mapped GGUF blocks.
//! Each job writes its own top-eight contribution, leaving the final ordered
//! reduction and the shared expert on the GPU.
use super::gguf::dense::{Q2, Q3, Q4, decode};
#[cfg(target_arch = "x86_64")]
use super::gguf::dense::{factors, scales};
use super::{TOP, gguf::Experts};
#[cfg(test)]
use half::f16;
use rayon::prelude::*;

pub(super) const WIDTH: usize = 2048;
const HIDDEN: usize = 512;

pub(super) struct CpuExperts {
    pool: rayon::ThreadPool,
}

impl CpuExperts {
    pub fn new() -> anyhow::Result<Self> {
        // Bound the worker count even on large hosts. There are only 512
        // independent hidden rows for the common one-miss case.
        let threads = std::thread::available_parallelism()?
            .get()
            .div_ceil(2)
            .min(8);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("cold-expert-{i}"))
            .build()?;
        Ok(Self { pool })
    }

    pub fn compute(
        &self,
        weights: &Experts<'_>,
        choices: &[[(usize, f32); TOP]],
        positions: &[usize],
        inputs: &[f32],
    ) -> Vec<f32> {
        let jobs: Vec<_> = positions
            .iter()
            .map(|&i| {
                let row = i / TOP;
                let (id, probability) = choices[row][i % TOP];
                (
                    weights.parts(id),
                    probability,
                    &inputs[row * WIDTH..][..WIDTH],
                )
            })
            .collect();
        let mut hidden = vec![0.; HIDDEN * jobs.len()];
        let mut results = vec![0.; WIDTH * jobs.len()];
        self.pool.install(|| {
            hidden
                .par_chunks_mut(32)
                .enumerate()
                .for_each(|(chunk, rows)| {
                    let start = chunk * 32;
                    let ([gate, up, _], _, x) = jobs[start / HIDDEN];
                    for (j, y) in rows.iter_mut().enumerate() {
                        let offset = (start % HIDDEN + j) * (WIDTH / 256 * Q2);
                        let g = dot::<Q2>(&gate[offset..][..8 * Q2], x);
                        let u = dot::<Q2>(&up[offset..][..8 * Q2], x);
                        *y = g * (1. / (1. + (-g).exp())) * u;
                    }
                });
            results
                .par_chunks_mut(128)
                .enumerate()
                .for_each(|(chunk, rows)| {
                    let start = chunk * 128;
                    let job = start / WIDTH;
                    let ([_, _, down], probability, _) = jobs[job];
                    let x = &hidden[job * HIDDEN..][..HIDDEN];
                    for (j, y) in rows.iter_mut().enumerate() {
                        let stride = down.len() / WIDTH;
                        let offset = (start % WIDTH + j) * stride;
                        let packed = &down[offset..][..stride];
                        *y = match stride / 2 {
                            Q2 => dot::<Q2>(packed, x),
                            Q3 => scalar_dot::<Q3>(packed, x),
                            Q4 => dot::<Q4>(packed, x),
                            _ => unreachable!("validated down projection"),
                        } * probability;
                    }
                });
        });
        results
    }
}

#[inline]
fn dot<const BLOCK: usize>(packed: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: both required instruction sets were checked at runtime.
        return unsafe { vector_dot::<BLOCK>(packed, x) };
    }
    scalar_dot::<BLOCK>(packed, x)
}

fn scalar_dot<const BLOCK: usize>(packed: &[u8], x: &[f32]) -> f32 {
    let mut result = 0.;
    for (block, row) in packed.chunks_exact(BLOCK).zip(x.chunks_exact(256)) {
        for (i, &value) in row.iter().enumerate() {
            result += value * decode::<BLOCK>(block, i);
        }
    }
    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vector_dot<const BLOCK: usize>(packed: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let bits = if BLOCK == Q2 { 2 } else { 4 };
    let group_size = if BLOCK == Q2 { 16 } else { 32 };
    let mask = _mm256_set1_epi32((1 << bits) - 1);
    let mut acc = _mm256_setzero_ps();
    for (block, row) in packed.chunks_exact(BLOCK).zip(x.chunks_exact(256)) {
        let (d, min) = factors::<BLOCK>(block);
        for group in 0..(256 / group_size) {
            let start = group * group_size;
            let (s, m) = scales::<BLOCK>(block, group);
            let scale = _mm256_set1_ps(d * s);
            let bias = _mm256_set1_ps(min * m);
            let shift = _mm256_set1_epi32((start / 32 * bits % 8) as i32);
            let base = 16 + (start * bits / 256) * 32 + start % 32;
            for k in (0..group_size).step_by(8) {
                let bytes = i64::from_le_bytes(block[base + k..][..8].try_into().unwrap());
                let lanes = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes));
                let codes = _mm256_and_si256(_mm256_srlv_epi32(lanes, shift), mask);
                let weights = _mm256_fmsub_ps(_mm256_cvtepi32_ps(codes), scale, bias);
                // SAFETY: each group divides the 256-value row into complete
                // eight-float slices. The intrinsic accepts unaligned input.
                let input = unsafe { _mm256_loadu_ps(row[start + k..][..8].as_ptr()) };
                acc = _mm256_fmadd_ps(weights, input, acc);
            }
        }
    }
    let pair = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let halves = _mm_hadd_ps(pair, pair);
    _mm_cvtss_f32(_mm_hadd_ps(halves, halves))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_rows_match_scalar_with_all_code_groups() {
        fn check<const BLOCK: usize>(blocks: usize) {
            let mut packed: Vec<_> = (0..BLOCK * blocks)
                .map(|i| (i * 71 + i / 3 + 13) as u8)
                .collect();
            for block in packed.chunks_exact_mut(BLOCK) {
                let p = if BLOCK == Q2 { 80 } else { 0 };
                block[p..p + 2].copy_from_slice(&f16::from_f32(0.003).to_le_bytes());
                block[p + 2..p + 4].copy_from_slice(&f16::from_f32(0.017).to_le_bytes());
            }
            let input: Vec<_> = (0..256 * blocks).map(|i| (i as f32 * 3.1).sin()).collect();
            let expected = scalar_dot::<BLOCK>(&packed, &input);
            let actual = dot::<BLOCK>(&packed, &input);
            assert!((expected - actual).abs() < 0.0001, "{expected} vs {actual}");
        }
        check::<Q2>(8);
        check::<Q4>(2);
    }
}
