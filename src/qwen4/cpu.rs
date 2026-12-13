//! CPU side of hybrid decode. Operate directly on the mapped GGUF blocks.
//! Each job writes its own top-eight contribution, leaving the final ordered
//! reduction and the shared expert on the GPU.
use super::{TOP, routing::Experts};
use half::f16;
use rayon::prelude::*;

pub(super) const WIDTH: usize = 2048;
const HIDDEN: usize = 512;
const Q2: usize = 84;
const Q4: usize = 144;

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
                        let offset = (start % WIDTH + j) * (HIDDEN / 256 * Q4);
                        *y = dot::<Q4>(&down[offset..][..2 * Q4], x) * probability;
                    }
                });
        });
        results
    }
}

#[inline]
fn factors<const BLOCK: usize>(block: &[u8]) -> (f32, f32) {
    let p = if BLOCK == Q2 { 80 } else { 0 };
    let get = |i| f16::from_le_bytes([block[i], block[i + 1]]).to_f32();
    (get(p), get(p + 2))
}

/// Scale and minimum codes. Q2_K uses one byte per group of 16, Q4_K
/// packs eight pairs of six-bit codes into 12 bytes.
#[inline]
fn scales<const BLOCK: usize>(block: &[u8], group: usize) -> (f32, f32) {
    let (s, m) = if BLOCK == Q2 {
        (block[group] & 15, block[group] >> 4)
    } else if group < 4 {
        (block[4 + group] & 63, block[8 + group] & 63)
    } else {
        let low = block[8 + group];
        (
            (low & 15) | ((block[group] >> 6) << 4),
            (low >> 4) | ((block[group + 4] >> 6) << 4),
        )
    };
    (s as f32, m as f32)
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
        let (d, min) = factors::<BLOCK>(block);
        for (i, &value) in row.iter().enumerate() {
            let (group, code) = if BLOCK == Q2 {
                let q = block[16 + (i / 128) * 32 + i % 32];
                (i / 16, (q >> (2 * (i / 32 % 4))) & 3)
            } else {
                let q = block[16 + (i / 64) * 32 + i % 32];
                (i / 32, (q >> (4 * (i / 32 % 2))) & 15)
            };
            let (s, m) = scales::<BLOCK>(block, group);
            result += value * (code as f32 * (s * d) - m * min);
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
