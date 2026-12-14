//! Last-position CPU check of the text head. The original BF16 matrix
//! stays memory mapped. No adapter or GPU cache is needed to read a trace.
use super::{BLOCKS, MAX_REPLAY, WIDTH, math, weights};
use anyhow::{Context, Result, ensure};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize, de};
use std::{fmt, io::Read, path::Path};

const SHARD: &str = "model-00043-of-00048.safetensors";
const VOCAB: usize = 129_280;

#[derive(Serialize)]
pub struct Prediction {
    pub model: &'static str,
    pub revision: &'static str,
    pub tokens: Vec<u32>,
    pub next_token: usize,
    pub logits: Vec<f32>,
}

#[derive(Deserialize)]
struct Header {
    model: String,
    revision: String,
    layer: usize,
    tokens: Vec<u32>,
}

#[derive(Deserialize)]
struct FinalBlock {
    #[serde(flatten)]
    header: Header,
    streams: Vec<Vec<f32>>,
    next_pre: Vec<[f32; 4]>,
}

// Skip intermediate activations as we parse. Only the final block needs
// to materialize any streams, even for traces with long token sequences.
struct Trace;

impl Header {
    fn matches(&self, layer: usize, tokens: &[u32]) -> bool {
        self.layer == layer
            && self.model == weights::SOURCE
            && self.revision == weights::REVISION
            && self.tokens == tokens
    }
}

impl<'de> de::Visitor<'de> for Trace {
    type Value = FinalBlock;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a complete {BLOCKS}-block DeepSeek replay")
    }

    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<FinalBlock, A::Error> {
        use de::Error;
        let first = seq
            .next_element::<Header>()?
            .ok_or_else(|| A::Error::invalid_length(0, &self))?;
        if !first.matches(0, &first.tokens)
            || !(1..=MAX_REPLAY).contains(&first.tokens.len())
            || first.tokens.iter().any(|&t| t as usize >= VOCAB)
        {
            return Err(A::Error::custom("invalid first block or replay tokens"));
        }
        for layer in 1..BLOCKS - 1 {
            let header = seq
                .next_element::<Header>()?
                .ok_or_else(|| A::Error::invalid_length(layer, &self))?;
            if !header.matches(layer, &first.tokens) {
                return Err(A::Error::custom(format!(
                    "invalid replay header at block {layer}"
                )));
            }
        }
        let last = seq
            .next_element::<FinalBlock>()?
            .ok_or_else(|| A::Error::invalid_length(BLOCKS - 1, &self))?;
        if !last.header.matches(BLOCKS - 1, &first.tokens) {
            return Err(A::Error::custom("invalid final replay header"));
        }
        if seq.next_element::<de::IgnoredAny>()?.is_some() {
            return Err(A::Error::invalid_length(BLOCKS + 1, &self));
        }
        Ok(last)
    }
}

fn project(matrix: &[u8], x: &[f32]) -> Result<(usize, Vec<f32>)> {
    ensure!(
        !x.is_empty() && !matrix.is_empty() && matrix.len().is_multiple_of(x.len() * 2),
        "invalid vocabulary projection shape"
    );
    // BF16 inputs multiply exactly in FP32. Use a wide sum to compare
    // against the NumPy oracle independently of the host BLAS reduction.
    let mut best = 0;
    let mut logits = Vec::with_capacity(matrix.len() / (x.len() * 2));
    for (i, row) in matrix.chunks_exact(x.len() * 2).enumerate() {
        let score = row
            .chunks_exact(2)
            .zip(x)
            .map(|(pair, &value)| {
                let w = bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
                f64::from(w) * f64::from(value)
            })
            .sum::<f64>() as f32;
        ensure!(score.is_finite(), "nonfinite logit at token {i}");
        logits.push(score);
        if score > logits[best] {
            best = i;
        }
    }
    Ok((best, logits))
}

/// Compute greedy next-token scores from an existing full replay. As for
/// the block weights, the original shard must stay immutable during use.
pub fn predict_from_trace(root: &Path, trace: impl Read) -> Result<Prediction> {
    use de::Deserializer;
    let mut json = serde_json::Deserializer::from_reader(trace);
    let block = json.deserialize_seq(Trace)?;
    json.end()?;
    let tokens = block.header.tokens;
    ensure!(
        block.streams.len() == tokens.len()
            && block.next_pre.len() == tokens.len()
            && block.streams.iter().all(|s| s.len() == 4 * WIDTH),
        "invalid final stream dimensions"
    );
    let last = tokens.len() - 1;
    let hidden = math::collapse(&block.streams[last], block.next_pre[last]);
    ensure!(
        hidden.iter().all(|x| x.is_finite()),
        "nonfinite final stream"
    );
    let bytes = weights::open(&root.join(SHARD))
        .context("run tools/fetch_deepseek_block.py --head-only")?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let norm = tensors.tensor("norm.weight")?;
    let head = tensors.tensor("head.weight")?;
    ensure!(
        norm.dtype() == Dtype::BF16
            && norm.shape() == [WIDTH]
            && head.dtype() == Dtype::BF16
            && head.shape() == [VOCAB, WIDTH],
        "invalid DeepSeek output tensors"
    );
    let x = math::norm(&hidden, &weights::bf16_values(norm.data()));
    let (next_token, logits) = project(head.data(), &x)?;
    Ok(Prediction {
        model: weights::SOURCE,
        revision: weights::REVISION,
        tokens,
        next_token,
        logits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_a_complete_trace_with_consistent_headers() {
        use de::Deserializer;
        let mut blocks: Vec<_> = (0..BLOCKS)
            .map(|layer| {
                serde_json::json!({
                    "model":weights::SOURCE, "revision":weights::REVISION, "layer":layer,
                    "tokens":[0], "streams":[[1.]], "next_pre":[[1.,0.,0.,0.]]
                })
            })
            .collect();
        let parse = |items: &[serde_json::Value]| {
            let data = serde_json::to_vec(items).unwrap();
            serde_json::Deserializer::from_slice(&data).deserialize_seq(Trace)
        };
        assert!(parse(&blocks).is_ok());
        assert!(parse(&blocks[..BLOCKS - 1]).is_err());
        blocks.push(blocks[0].clone());
        assert!(parse(&blocks).is_err());
        blocks.pop();
        blocks[28]["tokens"] = serde_json::json!([42]);
        assert!(parse(&blocks).is_err());
        blocks[28]["tokens"] = serde_json::json!([0]);
        blocks[BLOCKS - 1]["revision"] = serde_json::json!("unknown");
        assert!(parse(&blocks).is_err());
    }

    #[test]
    fn head_keeps_the_first_maximum_and_checks_rows() -> Result<()> {
        let matrix: Vec<_> = [-2., 1., 1., 2., 2., 0.]
            .into_iter()
            .flat_map(|w| bf16::from_f32(w).to_le_bytes())
            .collect();
        assert_eq!(project(&matrix, &[2., 1.])?, (1, vec![-3., 4., 4.]));
        assert!(project(&matrix[1..], &[2., 1.]).is_err());
        assert!(project(&matrix, &[f32::NAN, 1.]).is_err());
        Ok(())
    }
}
