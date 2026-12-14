//! Native text model profiles. GGUF metadata determines the model, never the
//! directory name. Profiles share the 40-layer, 2048-channel MoE executor.
use anyhow::{Result, bail, ensure};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Model {
    #[default]
    Qwen4,
    Qwen35,
    Qwen36,
}

/// Architectural choices consumed by the shared graph builder. Expert
/// encoding is selected for the supported Q2_K files of each family.
pub(crate) struct Profile {
    pub architecture: &'static str,
    pub hyper_connections: bool,
    pub per_layer_embeddings: bool,
    pub sparse_attention: bool,
    pub split_recurrent: bool,
    pub silu_gate: bool,
    pub mixed_down: bool,
}

const QWEN4_EXP: Profile = Profile {
    architecture: "qwen4exp",
    hyper_connections: true,
    per_layer_embeddings: true,
    sparse_attention: true,
    split_recurrent: false,
    silu_gate: false,
    mixed_down: false,
};

const QWEN35_MOE: Profile = Profile {
    architecture: "qwen35moe",
    hyper_connections: false,
    per_layer_embeddings: false,
    sparse_attention: false,
    split_recurrent: true,
    silu_gate: true,
    mixed_down: true,
};

impl Model {
    pub const ALL: [Self; 3] = [Self::Qwen4, Self::Qwen36, Self::Qwen35];

    pub const fn default_dir(self) -> &'static str {
        match self {
            Self::Qwen4 => "artifacts/qwen4-q2k",
            Self::Qwen35 => "artifacts/qwen35-q2k",
            Self::Qwen36 => "artifacts/qwen36-q2k",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen4 => "Qwen4-35B-A3B",
            Self::Qwen35 => "Qwen3.5-35B-A3B",
            Self::Qwen36 => "Qwen3.6-35B-A3B",
        }
    }

    pub fn architecture(self) -> &'static str {
        self.profile().architecture
    }

    pub fn supports_kv_migration(self) -> bool {
        self.profile().sparse_attention
    }

    pub fn supports_dflash(self) -> bool {
        self == Self::Qwen4
    }

    pub(crate) fn profile(self) -> &'static Profile {
        match self {
            Self::Qwen4 => &QWEN4_EXP,
            Self::Qwen35 | Self::Qwen36 => &QWEN35_MOE,
        }
    }
}

#[derive(Default)]
pub(crate) struct Metadata {
    pub architecture: String,
    pub basename: String,
    pub tokenizer: String,
    pub fields: HashMap<String, u32>,
}

// The shaders use fixed geometry. Reject other sizes, including larger
// qwen35moe checkpoints, before any GPU allocations or dispatches.
const QWEN35: &[(&str, u32)] = &[
    ("embedding_length", 2048),
    ("attention.head_count", 16),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 256),
    ("attention.value_length", 256),
    ("attention.layer_norm_rms_epsilon", 1e-6_f32.to_bits()),
    ("expert_count", 256),
    ("expert_used_count", 8),
    ("expert_feed_forward_length", 512),
    ("expert_shared_feed_forward_length", 512),
    ("ssm.conv_kernel", 4),
    ("ssm.state_size", 128),
    ("ssm.group_count", 16),
    ("ssm.time_step_rank", 32),
    ("ssm.inner_size", 4096),
    ("full_attention_interval", 4),
    ("rope.dimension_count", 64),
    ("rope.freq_base", 10_000_000_f32.to_bits()),
];

impl Metadata {
    pub fn resolve(&self) -> Result<Model> {
        let model = match self.architecture.as_str() {
            "qwen4exp" => {
                ensure!(self.tokenizer == "qwen4", "expected qwen4 tokenizer");
                Model::Qwen4
            }
            "qwen35moe" => {
                ensure!(self.tokenizer == "qwen35", "expected qwen35 tokenizer");
                for &(name, expected) in QWEN35 {
                    ensure!(
                        self.fields.get(name) == Some(&expected),
                        "unsupported qwen35moe.{name}"
                    );
                }
                // Some GGUFs append an optional multi-token prediction block.
                let mtp = self
                    .fields
                    .get("nextn_predict_layers")
                    .copied()
                    .unwrap_or(0);
                ensure!(
                    mtp <= 1 && self.fields.get("block_count") == Some(&(40 + mtp)),
                    "expected 40 text layers and at most one MTP layer"
                );
                match self.basename.as_str() {
                    "Qwen3.5" => Model::Qwen35,
                    "Qwen3.6" => Model::Qwen36,
                    other => bail!("unsupported qwen35moe basename {other:?}"),
                }
            }
            arch => bail!("unsupported GGUF architecture {arch:?}, expected qwen4exp or qwen35moe"),
        };
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identify_text_backbones_and_reject_incompatible_geometry() {
        let mut m = Metadata {
            architecture: "qwen35moe".into(),
            basename: "Qwen3.5".into(),
            tokenizer: "qwen35".into(),
            fields: QWEN35.iter().map(|&(k, v)| (k.into(), v)).collect(),
        };
        m.fields.insert("block_count".into(), 40);
        assert_eq!(m.resolve().unwrap(), Model::Qwen35);
        m.basename = "Qwen3.6".into();
        m.fields.insert("block_count".into(), 41);
        assert!(m.resolve().is_err());
        m.fields.insert("nextn_predict_layers".into(), 1);
        assert_eq!(m.resolve().unwrap(), Model::Qwen36);
        m.fields.insert("expert_used_count".into(), 10);
        assert!(m.resolve().is_err());
        m.architecture = "qwen35".into();
        assert!(m.resolve().is_err());
    }
}
