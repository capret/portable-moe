use crate::{Error, Result};

pub(crate) const BLOCK: usize = 32;
pub(crate) const PER_WORD: usize = 8;
pub(crate) const WORDS_PER_BLOCK: usize = BLOCK / PER_WORD;

/// Row-major symmetric INT4. Each block of 32 weights has one FP32 scale.
/// Codes 1..=15 represent -7..=7 with zero at 8. A final short block is padded.
pub struct Q4Matrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) words: Vec<u32>,
    pub(crate) scales: Vec<f32>,
}

impl Q4Matrix {
    pub fn quantize(rows: usize, cols: usize, values: &[f32]) -> Result<Self> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(values.len()) {
            return Err(Error::Shape("expected a nonempty row-major weight matrix"));
        }
        if values.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteWeight);
        }
        let blocks_per_row = cols.div_ceil(BLOCK);
        let mut scales = Vec::with_capacity(rows * blocks_per_row);
        let mut words = Vec::with_capacity(rows * blocks_per_row * WORDS_PER_BLOCK);
        for row in values.chunks_exact(cols) {
            for block in row.chunks(BLOCK) {
                let peak = block.iter().fold(0.0_f32, |acc, x| acc.max(x.abs()));
                let scale = if peak == 0.0 {
                    0.0
                } else {
                    (peak / 7.0).max(f32::from_bits(1))
                };
                scales.push(scale);
                let mut packed = [0x8888_8888; WORDS_PER_BLOCK];
                for (index, value) in block.iter().enumerate() {
                    let q = if scale == 0.0 {
                        0
                    } else {
                        (value / scale).round().clamp(-7.0, 7.0) as i32
                    };
                    let shift = (index % PER_WORD) * 4;
                    let word = &mut packed[index / PER_WORD];
                    *word = (*word & !(15 << shift)) | (((q + 8) as u32) << shift);
                }
                words.extend_from_slice(&packed);
            }
        }
        Ok(Self {
            rows,
            cols,
            words,
            scales,
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn packed_bytes(&self) -> usize {
        (self.words.len() + self.scales.len()) * 4
    }

    pub(crate) fn dot(&self, row: usize, input: &[f64]) -> f64 {
        input
            .iter()
            .enumerate()
            .map(|(col, &x)| x * self.value(row, col))
            .sum()
    }

    /// Expand the packed weights into row-major FP32 for dense backends.
    pub fn dequantize(&self) -> Vec<f32> {
        (0..self.rows)
            .flat_map(|row| (0..self.cols).map(move |col| self.value(row, col) as f32))
            .collect()
    }

    fn value(&self, row: usize, col: usize) -> f64 {
        let first_block = row * self.cols.div_ceil(BLOCK);
        let block = first_block + col / BLOCK;
        let word = self.words[block * WORDS_PER_BLOCK + col % BLOCK / PER_WORD];
        let code = (word >> (4 * (col % PER_WORD))) & 15;
        (code as f64 - 8.0) * f64::from(self.scales[block])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_signed_nibbles_and_neutral_padding() {
        let matrix = Q4Matrix::quantize(1, 5, &[-7., -1., 0., 1., 7.]).unwrap();
        assert_eq!(matrix.scales, [1.0]);
        assert_eq!(
            matrix.words,
            [0x888f_9871, 0x8888_8888, 0x8888_8888, 0x8888_8888]
        );
        assert_eq!(matrix.dot(0, &[1., 2., 3., 4., 5.]), 30.);
    }

    #[test]
    fn resets_scales_at_row_boundaries() {
        let mut values = vec![0.; 66];
        values[32] = 70.;
        values[33] = -7.;
        let matrix = Q4Matrix::quantize(2, 33, &values).unwrap();
        assert_eq!(matrix.scales, [0., 10., 1., 0.]);
        assert_eq!(matrix.dot(0, &[1.; 33]), 70.);
        assert_eq!(matrix.dot(1, &[1.; 33]), -7.);
    }

    #[test]
    fn rejects_invalid_weights() {
        assert!(Q4Matrix::quantize(1, 1, &[f32::NAN]).is_err());
        assert!(Q4Matrix::quantize(2, 2, &[0.; 3]).is_err());
        assert!(Q4Matrix::quantize(1, 0, &[]).is_err());
    }
}
