use super::gguf::Checkpoint;
use anyhow::{Context, Result, ensure};
use fancy_regex::Regex;
use std::collections::HashMap;

/// Qwen4's byte-level BPE, using the GGUF vocabulary and merge order.
pub(super) struct Tokenizer {
    max_message_bytes: usize,
    pieces: Vec<Vec<u8>>,
    ranks: HashMap<(u32, u32), (usize, u32)>,
    bytes: [u32; 256],
    pattern: Regex,
    special: HashMap<String, u32>,
}
impl Tokenizer {
    pub fn new(weights: &mut Checkpoint, context: usize) -> Result<Self> {
        let tokens = std::mem::take(&mut weights.vocab);
        ensure!(tokens.len() == 248320, "unexpected vocabulary");
        let ids: HashMap<_, _> = tokens
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i as u32))
            .collect();
        let mut bytes = [0; 256];
        let mut decode = HashMap::new();
        let mut next = 256;
        for b in 0..=255u8 {
            let c = match b {
                33..=126 | 161..=172 | 174..=255 => char::from(b),
                _ => {
                    next += 1;
                    char::from_u32(next - 1).unwrap()
                }
            };
            bytes[b as usize] = *ids
                .get(c.to_string().as_str())
                .context("missing byte token")?;
            decode.insert(c, b);
        }
        let mut ranks = HashMap::new();
        for (rank, pair) in weights.merges.drain(..).enumerate() {
            let (a, b) = pair.split_once(' ').context("invalid BPE pair")?;
            let id = |s: &str| ids.get(s).copied().context("invalid BPE token");
            ranks.insert((id(a)?, id(b)?), (rank, id(&format!("{a}{b}"))?));
        }
        let pieces = tokens
            .iter()
            .map(|t| {
                t.chars()
                    .map(|c| decode.get(&c).copied())
                    .collect::<Option<Vec<_>>>()
                    .unwrap_or_else(|| t.as_bytes().to_vec())
            })
            .collect();
        let mut special = HashMap::new();
        for name in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
            special.insert(
                name.to_owned(),
                *ids.get(name).context("missing chat token")?,
            );
        }
        let pattern = Regex::new(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )?;
        Ok(Self {
            max_message_bytes: context * 8,
            pieces,
            ranks,
            bytes,
            pattern,
            special,
        })
    }
    fn encode(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        // Bound raw BPE work separately from the final token budget.
        ensure!(
            text.len() <= self.max_message_bytes,
            "message exceeds {} UTF-8 bytes",
            self.max_message_bytes
        );
        for part in self.pattern.find_iter(text) {
            let mut ids: Vec<_> = part?
                .as_str()
                .bytes()
                .map(|b| self.bytes[b as usize])
                .collect();
            while let Some((_, i, new)) = ids
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| {
                    let &(rank, id) = self.ranks.get(&(w[0], w[1]))?;
                    Some((rank, i, id))
                })
                .min()
            {
                ids[i] = new;
                ids.remove(i + 1);
            }
            out.extend(ids);
        }
        Ok(())
    }
    pub fn chat(&self, messages: &[(&str, &str)]) -> Result<Vec<u32>> {
        let mut ids = vec![];
        for (role, text) in std::iter::once(("system", "Reasoning effort is set to off."))
            .chain(messages.iter().copied())
        {
            ensure!(
                matches!(role, "user" | "assistant" | "system"),
                "unsupported chat role"
            );
            ids.push(self.special["<|im_start|>"]);
            self.encode(&format!("{role}\n"), &mut ids)?;
            if role == "assistant" {
                ids.extend([self.special["<think>"], self.special["</think>"]]);
            }
            self.encode(text, &mut ids)?;
            ids.push(self.special["<|im_end|>"]);
            self.encode("\n", &mut ids)?;
        }
        ids.push(self.special["<|im_start|>"]);
        self.encode("assistant\n", &mut ids)?;
        ids.extend([self.special["<think>"], self.special["</think>"]]);
        Ok(ids)
    }
    pub fn decode(&self, ids: &[u32]) -> String {
        let data: Vec<_> = ids
            .iter()
            .flat_map(|&id| self.pieces[id as usize].iter().copied())
            .collect();
        String::from_utf8_lossy(&data).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires the three Qwen4 GGUF shards"]
    fn reference_prompt() {
        let mut model = Checkpoint::open(std::path::Path::new("artifacts/qwen4-q2k")).unwrap();
        let tokenizer = Tokenizer::new(&mut model, crate::qwen4::CONTEXT).unwrap();
        let ids = tokenizer
            .chat(&[("user", "What is 17 + 25? Answer with just the number.")])
            .unwrap();
        assert_eq!(
            ids,
            [
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045,
                846, 198, 3710, 369, 220, 16, 22, 478, 220, 17, 20, 30, 21134, 440, 1066, 279,
                1324, 13, 248046, 198, 248045, 74455, 198, 248068, 248069
            ]
        );
        let mut text = vec![];
        tokenizer.encode("Rust 和 GPU 🦀", &mut text).unwrap();
        assert_eq!(tokenizer.decode(&text), "Rust 和 GPU 🦀");
    }
}
