use crate::{Error, Q4Matrix, Result};

/// A bias-free SwiGLU feed-forward expert with gate/up [hidden, model]
/// and down [model, hidden]. Inputs and outputs are token-major.
pub struct Expert {
    pub(crate) gate: Q4Matrix,
    pub(crate) up: Q4Matrix,
    pub(crate) down: Q4Matrix,
}

impl Expert {
    pub fn new(gate: Q4Matrix, up: Q4Matrix, down: Q4Matrix) -> Result<Self> {
        if gate.shape() != up.shape() || down.shape() != (gate.cols, gate.rows) {
            return Err(Error::Shape("incompatible gate, up and down projections"));
        }
        Ok(Self { gate, up, down })
    }

    pub fn model_width(&self) -> usize {
        self.gate.cols
    }

    pub fn hidden_width(&self) -> usize {
        self.gate.rows
    }

    pub fn packed_bytes(&self) -> usize {
        self.gate.packed_bytes() + self.up.packed_bytes() + self.down.packed_bytes()
    }

    /// Independent FP64 reference over the same quantized weights.
    pub fn reference(&self, tokens: &[f32]) -> Result<Vec<f32>> {
        if tokens.is_empty() || !tokens.len().is_multiple_of(self.model_width()) {
            return Err(Error::Shape("expected one or more complete input tokens"));
        }
        let mut output = Vec::with_capacity(tokens.len());
        for token in tokens.chunks_exact(self.model_width()) {
            let input: Vec<_> = token.iter().copied().map(f64::from).collect();
            let hidden: Vec<_> = (0..self.hidden_width())
                .map(|row| {
                    let gate = self.gate.dot(row, &input);
                    gate / (1.0 + (-gate).exp()) * self.up.dot(row, &input)
                })
                .collect();
            output.extend((0..self.model_width()).map(|row| self.down.dot(row, &hidden) as f32));
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_applies_gate_up_and_down_in_order() {
        let single = |weight| Q4Matrix::quantize(1, 1, &[weight]).unwrap();
        let expert = Expert::new(single(1.), single(2.), single(3.)).unwrap();
        let result = expert.reference(&[1., -1.]).unwrap();
        assert!((result[0] - 4.386_351_6).abs() < 1e-5);
        assert!((result[1] - 1.613_648_5).abs() < 1e-5);
        assert!(expert.reference(&[]).is_err());
    }

    #[test]
    fn rejects_mismatched_projections() {
        let weights = || Q4Matrix::quantize(2, 1, &[1., 2.]).unwrap();
        assert!(Expert::new(weights(), weights(), weights()).is_err());
    }
}
