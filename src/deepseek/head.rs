//! Last-position text head. The CPU path reads the mapped BF16 matrix
//! directly. The optional device sees only one chunk of rows at a time.
use super::{BLOCKS, MAX_REPLAY, WIDTH, device::Device, math, weights};
use anyhow::{Context, Result, ensure};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize, de};
use std::{fmt, io::Read, path::Path};

const SHARD: &str = "model-00043-of-00048.safetensors";
pub(super) const VOCAB: usize = 129_280;

#[derive(Serialize)]
pub struct Prediction {
    pub model: &'static str,
    pub revision: &'static str,
    pub tokens: Vec<u32>,
    pub next_token: usize,
    pub logits: Vec<f32>,
}

#[derive(Deserialize)]
pub(super) struct Header {
    model: String,
    revision: String,
    pub(super) layer: usize,
    pub(super) tokens: Vec<u32>,
}

#[derive(Deserialize)]
pub(super) struct Block {
    #[serde(flatten)]
    pub(super) header: Header,
    pub(super) streams: Vec<Vec<f32>>,
    pub(super) next_pre: Vec<[f32; 4]>,
}

impl Block {
    fn validate(&self) -> Result<()> {
        let count = self.header.tokens.len();
        ensure!(
            self.streams.len() == count
                && self.next_pre.len() == count
                && self
                    .streams
                    .iter()
                    .all(|s| s.len() == 4 * WIDTH && s.iter().all(|v| v.is_finite()))
                && self.next_pre.iter().flatten().all(|v| v.is_finite()),
            "invalid replay streams at block {}",
            self.header.layer
        );
        Ok(())
    }
}

// The head skips intermediate tensors. Incremental decode consumes one
// block at a time to restore the following block's attention history.
type Restore<'a> = &'a mut dyn FnMut(&Block) -> Result<()>;
struct Trace<'a>(Option<Restore<'a>>);

fn check_header(header: &Header, layer: usize, tokens: &mut Option<Vec<u32>>) -> Result<()> {
    ensure!(
        header.layer == layer
            && header.model == weights::SOURCE
            && header.revision == weights::REVISION,
        "invalid replay header at block {layer}"
    );
    if let Some(first) = tokens {
        ensure!(header.tokens == *first, "inconsistent replay tokens");
    } else {
        ensure!(
            (1..=MAX_REPLAY).contains(&header.tokens.len())
                && header.tokens.iter().all(|&t| (t as usize) < VOCAB),
            "invalid replay tokens"
        );
        *tokens = Some(header.tokens.clone());
    }
    Ok(())
}

impl<'de> de::Visitor<'de> for Trace<'_> {
    type Value = Block;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a complete {BLOCKS}-block DeepSeek replay")
    }

    fn visit_seq<A: de::SeqAccess<'de>>(mut self, mut seq: A) -> Result<Block, A::Error> {
        use de::Error;
        let mut tokens = None;
        for layer in 0..BLOCKS - 1 {
            let header = if self.0.is_some() {
                let block = seq
                    .next_element::<Block>()?
                    .ok_or_else(|| A::Error::invalid_length(layer, &self))?;
                check_header(&block.header, layer, &mut tokens).map_err(A::Error::custom)?;
                block.validate().map_err(A::Error::custom)?;
                if let Some(restore) = self.0.as_mut() {
                    restore(&block).map_err(|e| A::Error::custom(format!("{e:#}")))?;
                }
                continue;
            } else {
                seq.next_element::<Header>()?
                    .ok_or_else(|| A::Error::invalid_length(layer, &self))?
            };
            check_header(&header, layer, &mut tokens).map_err(A::Error::custom)?;
        }
        let last = seq
            .next_element::<Block>()?
            .ok_or_else(|| A::Error::invalid_length(BLOCKS - 1, &self))?;
        check_header(&last.header, BLOCKS - 1, &mut tokens).map_err(A::Error::custom)?;
        if seq.next_element::<de::IgnoredAny>()?.is_some() {
            return Err(A::Error::invalid_length(BLOCKS + 1, &self));
        }
        Ok(last)
    }
}

fn project(dev: Option<&Device>, matrix: &[u8], x: &[f32]) -> Result<(usize, Vec<f32>)> {
    ensure!(
        !x.is_empty() && !matrix.is_empty() && matrix.len().is_multiple_of(x.len() * 2),
        "invalid vocabulary projection shape"
    );
    // BF16 inputs multiply exactly in FP32. Use a wide sum to compare
    // against the NumPy oracle independently of the host BLAS reduction.
    let logits = if let Some(dev) = dev {
        dev.project_bf16(None, "head.weight", matrix, x)?
    } else {
        matrix
            .chunks_exact(x.len() * 2)
            .map(|row| {
                row.chunks_exact(2)
                    .zip(x)
                    .map(|(pair, &value)| {
                        let w = bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
                        f64::from(w) * f64::from(value)
                    })
                    .sum::<f64>() as f32
            })
            .collect()
    };
    let mut best = 0;
    for (i, &score) in logits.iter().enumerate() {
        ensure!(score.is_finite(), "nonfinite logit at token {i}");
        if score > logits[best] {
            best = i;
        }
    }
    Ok((best, logits))
}

/// Compute greedy next-token scores from an existing full replay. As for
/// the block weights, the original shard must stay immutable during use.
pub fn predict_from_trace(root: &Path, trace: impl Read) -> Result<Prediction> {
    read_and_predict(root, trace, None, None)
}

pub(super) fn read_and_predict(
    root: &Path,
    trace: impl Read,
    dev: Option<&Device>,
    restore: Option<Restore<'_>>,
) -> Result<Prediction> {
    use de::Deserializer;
    let mut json = serde_json::Deserializer::from_reader(trace);
    let block = json.deserialize_seq(Trace(restore))?;
    json.end()?;
    block.validate()?;
    let tokens = block.header.tokens;
    let last = tokens.len() - 1;
    predict(
        root,
        dev,
        tokens,
        &block.streams[last],
        block.next_pre[last],
    )
}

pub(super) fn predict(
    root: &Path,
    dev: Option<&Device>,
    tokens: Vec<u32>,
    streams: &[f32],
    pre: [f32; 4],
) -> Result<Prediction> {
    let hidden = math::collapse(streams, pre);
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
    let (next_token, logits) = project(dev, head.data(), &x)?;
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
            serde_json::Deserializer::from_slice(&data).deserialize_seq(Trace(None))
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
        assert_eq!(project(None, &matrix, &[2., 1.])?, (1, vec![-3., 4., 4.]));
        assert!(project(None, &matrix[1..], &[2., 1.]).is_err());
        assert!(project(None, &matrix, &[f32::NAN, 1.]).is_err());
        Ok(())
    }
}
