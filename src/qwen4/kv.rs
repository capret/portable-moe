//! Per-engine storage format for target and optional DFlash keys and values.
//! Sparse indexer state and all arithmetic remain FP32.
use super::{CONTEXT, LAYERS, draft};
use anyhow::Result;

#[derive(
    Debug,
    Default,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    serde::Serialize,
    serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum KvCache {
    #[default]
    F32,
    F16,
    /// Symmetric INT8 with a separate FP32 scale per 64 K or V channels.
    Int8,
    /// Signed four-bit pairs with FP32 scales per 64 K or V channels.
    Int4,
}

impl std::str::FromStr for KvCache {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "int8" => Ok(Self::Int8),
            "int4" => Ok(Self::Int4),
            _ => anyhow::bail!("expected --kv-cache f32|f16|int8|int4"),
        }
    }
}

impl KvCache {
    pub(super) fn values_per_word(self) -> usize {
        match self {
            Self::F32 => 1,
            Self::F16 => 2,
            Self::Int8 => 4,
            Self::Int4 => 8,
        }
    }

    // INT8 distributes each 64-channel group over four parallel time rows.
    pub(super) fn value_groups(self) -> usize {
        match self {
            Self::F16 => 16 * 2,
            Self::F32 | Self::Int8 | Self::Int4 => 16 * 4,
        }
    }

    pub(super) fn target_words(self, rows: usize) -> usize {
        // Keep in sync with KV_ROW in attention.wgsl. Scales travel with the page.
        let scales = if matches!(self, Self::Int8 | Self::Int4) {
            1024 / 64
        } else {
            0
        };
        rows * (1024 / self.values_per_word() + scales)
    }

    pub(super) fn attention_bytes(self, rows: usize) -> usize {
        // Reserve raw indexer keys and a pooled key for each group of four.
        (self.target_words(rows) + rows * (128 + 128 / 4)) * 4
    }

    /// All target attention layers including scales and the sparse index.
    /// Excludes fixed per-chat state such as the DFlash rings.
    pub fn attention_bytes_per_token(self) -> usize {
        self.attention_bytes(1) * (LAYERS / 4)
    }

    // DFlash has bounded private rings and uses a different NeoX pair layout.
    pub(super) fn draft_format(self) -> Self {
        match self {
            Self::Int8 | Self::Int4 => Self::F16,
            other => other,
        }
    }

    pub(super) fn draft_bytes(self) -> usize {
        draft::KV_ROWS * 512 * 4 / self.draft_format().values_per_word()
    }

    /// KV payload for one default-length chat. See Engine::kv_bytes_per_session
    /// for the actual page allocation of a configured engine.
    pub fn bytes_per_session(self, dflash: bool) -> usize {
        self.bytes_for_rows(CONTEXT, dflash)
    }

    pub(super) fn bytes_for_rows(self, rows: usize, dflash: bool) -> usize {
        self.target_words(rows) * 4 * (LAYERS / 4)
            + if dflash {
                self.draft_bytes() * draft::TAPS.len()
            } else {
                0
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_matches_storage() {
        for (name, format) in [
            ("f32", KvCache::F32),
            ("f16", KvCache::F16),
            ("int8", KvCache::Int8),
            ("int4", KvCache::Int4),
        ] {
            assert_eq!(name.parse::<KvCache>().unwrap(), format);
            assert_eq!(serde_json::to_value(format).unwrap(), name);
            assert_eq!(
                format.attention_bytes(CONTEXT) - format.target_words(CONTEXT) * 4,
                CONTEXT * 160 * 4
            );
        }
        assert_eq!(KvCache::Int4.target_words(64), 64 * (128 + 16));
        assert_eq!(KvCache::Int4.attention_bytes_per_token(), 12_160);
        assert_eq!(KvCache::Int4.draft_bytes(), KvCache::F16.draft_bytes());
        assert_eq!(KvCache::Int8.target_words(64), 64 * (256 + 16));
        assert_eq!(KvCache::Int8.attention_bytes(64), 64 * (1088 + 640));
        assert_eq!(KvCache::Int8.attention_bytes_per_token(), 17_280);
        assert_eq!(KvCache::Int8.draft_bytes(), KvCache::F16.draft_bytes());
        assert!("q8".parse::<KvCache>().is_err());
        for draft in [true, false] {
            assert_eq!(
                KvCache::F16.bytes_per_session(draft) * 2,
                KvCache::F32.bytes_per_session(draft)
            );
        }
    }
}
