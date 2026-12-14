//! Single-sequence dense Qwen inference. The GGUF embeddings stay mapped
//! on the host. All projections and persistent sequence state live on wgpu.
mod graph;
mod plan;

use super::{
    ContextSize, NativeCheckpoint, SlotCount, Tokenizer,
    gguf::{
        Checkpoint, Q4K,
        dense::{Q4, decode},
    },
    ms,
};
use crate::{gpu::Gpu, models::Model};
use anyhow::{Context, Result, ensure};
use plan::*;
use std::time::Instant;

pub(super) fn validate(weights: &Checkpoint) -> Result<()> {
    Plan::new(weights).map(drop)
}

#[derive(serde::Serialize)]
pub struct MemoryPlan {
    pub weight_bytes: u64,
    pub recurrent_bytes: u64,
    pub kv_bytes: u64,
    pub context_length: usize,
    pub reserve_mib: u32,
}

impl MemoryPlan {
    fn resolve(
        model_limit: usize,
        requested: ContextSize,
        weight_bytes: u64,
        binding: u64,
        budget: Option<crate::gpu::MemoryBudget>,
    ) -> Result<Self> {
        let recurrent_bytes = ((LAYERS - LAYERS / 4) * RECURRENT_WORDS * 4) as u64;
        let per_token = (LAYERS / 4 * KV_WORDS * 4) as u64;
        let reserve_mib = SlotCount::Adaptive.reserve(None, budget);
        let limit = model_limit.min((binding / (KV_WORDS * 4) as u64) as usize);
        let feasible = if let Some(b) = budget {
            let fixed = weight_bytes
                + recurrent_bytes
                + (u64::from(reserve_mib) << 20)
                + super::budget::PAD;
            limit.min((b.available().saturating_sub(fixed) / per_token) as usize)
        } else {
            // Without a live budget, auto stays within the default request.
            limit.min(requested.fixed().unwrap_or(super::CONTEXT))
        };
        let context_length = requested.fixed().unwrap_or(feasible);
        ensure!(
            context_length >= 1 && context_length <= feasible,
            "dense context of {context_length} exceeds model, binding or available memory limit ({feasible} tokens, {reserve_mib} MiB reserved). Try --context auto or free GPU memory"
        );
        Ok(Self {
            weight_bytes,
            recurrent_bytes,
            kv_bytes: context_length as u64 * per_token,
            context_length,
            reserve_mib,
        })
    }
}

pub struct DenseEngine {
    weights: Checkpoint,
    tokenizer: Tokenizer,
    graph: graph::Graph,
    memory: MemoryPlan,
}

#[derive(serde::Serialize)]
pub struct Report {
    pub prompt_tokens: usize,
    pub tokens: Vec<u32>,
    pub output: String,
    pub eos: bool,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_per_second: f64,
    pub decode_per_second: f64,
    pub last_token_ms: Option<f64>,
}

impl DenseEngine {
    pub fn load(checkpoint: NativeCheckpoint, context: ContextSize) -> Result<Self> {
        Self::load_inner(checkpoint, context, None)
    }

    /// For one-shot requests reserve only the positions the request can
    /// actually touch. The configured context remains an admission limit.
    pub fn load_for_request(
        checkpoint: NativeCheckpoint,
        context: ContextSize,
        messages: &[(&str, &str)],
        limit: usize,
    ) -> Result<Self> {
        ensure!(
            !messages.is_empty() && limit > 0,
            "expected messages and a positive token count"
        );
        Self::load_inner(checkpoint, context, Some((messages, limit)))
    }

    fn load_inner(
        checkpoint: NativeCheckpoint,
        context: ContextSize,
        request: Option<(&[(&str, &str)], usize)>,
    ) -> Result<Self> {
        let mut weights = checkpoint.0;
        ensure!(weights.model == Model::Qwen38Dense, "expected Qwen3.8-27B");
        let cap = context
            .fixed()
            .unwrap_or(weights.context_length)
            .min(weights.context_length);
        let tokenizer = Tokenizer::new(&mut weights, cap)?;
        let context = if let Some((messages, limit)) = request {
            let required = tokenizer
                .chat(messages)?
                .len()
                .checked_add(limit)
                .context("token count overflow")?;
            ensure!(
                required <= cap,
                "the dense request needs {required} positions, exceeding the {cap}-token limit"
            );
            ContextSize::Fixed(required)
        } else {
            context
        };
        let gpu = Gpu::open();
        let limits = gpu.raw_device.limits();
        let binding = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let plan = Plan::new(&weights)?;
        let memory = MemoryPlan::resolve(
            weights.context_length,
            context,
            plan.weight_bytes(),
            binding,
            gpu.memory_budget(),
        )?;
        let graph = graph::Graph::build(gpu, &plan, memory.context_length)?;
        weights.release_views()?;
        Ok(Self {
            weights,
            tokenizer,
            graph,
            memory,
        })
    }

    pub fn memory(&self) -> &MemoryPlan {
        &self.memory
    }

    pub fn prompt_ids(&self, messages: &[(&str, &str)]) -> Result<Vec<u32>> {
        self.tokenizer.chat(messages)
    }

    /// Start with fresh history. Causal prefill skips the vocabulary head
    /// until the final prompt row, which also produces the first token.
    pub fn generate(&mut self, messages: &[(&str, &str)], limit: usize) -> Result<Report> {
        let prompt = self.prompt_ids(messages)?;
        ensure!(
            limit > 0 && !messages.is_empty(),
            "expected messages and a positive token count"
        );
        ensure!(
            limit <= self.memory.context_length.saturating_sub(prompt.len()),
            "prompt and generation exceed the dense context"
        );
        let table = self
            .weights
            .data("token_embd.weight", &[WIDTH, VOCAB], Q4K)?;
        let mut embedding = vec![0f32; WIDTH];
        let mut step = |id: u32, pos: usize, predict: bool| -> Result<Option<u32>> {
            ensure!((id as usize) < VOCAB, "invalid embedding index");
            let stride = WIDTH / 256 * Q4;
            let row = &table[id as usize * stride..][..stride];
            for (out, block) in embedding.chunks_exact_mut(256).zip(row.chunks_exact(Q4)) {
                for (i, v) in out.iter_mut().enumerate() {
                    *v = decode::<Q4>(block, i);
                }
            }
            self.graph.step(pos, &embedding, predict)
        };
        let mut tokens = Vec::new();
        let start = Instant::now();
        let mut next = None;
        for (pos, &id) in prompt.iter().enumerate() {
            next = step(id, pos, pos + 1 == prompt.len())?;
        }
        let prefill_ms = ms(start);
        let mut last_token_ms = None;
        let mut eos = false;
        let mut predicted = next.context("empty prompt")?;
        loop {
            if matches!(predicted, 248044 | 248046) {
                eos = true;
                break;
            }
            last_token_ms = Some(ms(start));
            tokens.push(predicted);
            if tokens.len() == limit {
                break;
            }
            predicted = step(predicted, prompt.len() + tokens.len() - 1, true)?
                .context("missing prediction")?;
        }
        let decode_ms = ms(start) - prefill_ms;
        let decoded = tokens.len().saturating_sub(1) + usize::from(eos && !tokens.is_empty());
        Ok(Report {
            prompt_tokens: prompt.len(),
            output: self.tokenizer.decode(&tokens),
            tokens,
            eos,
            prefill_ms,
            decode_ms,
            prefill_per_second: 1000. * prompt.len() as f64 / prefill_ms.max(1e-6),
            decode_per_second: 1000. * decoded as f64 / decode_ms.max(1e-6),
            last_token_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_tracks_binding_budget_and_request() {
        let auto = ContextSize::Auto;
        let binding = 128 << 20;
        let b = crate::gpu::MemoryBudget {
            heap_bytes: 8 << 30,
            budget_bytes: 8 << 30,
            usage_bytes: 0,
            dedicated_used_bytes: None,
        };
        let m = MemoryPlan::resolve(262144, auto, 1 << 30, binding, Some(b)).unwrap();
        assert_eq!(m.context_length, 16384);
        assert_eq!(m.kv_bytes, 2 << 30);
        assert!(MemoryPlan::resolve(262144, auto, 8 << 30, binding, Some(b)).is_err());
        assert!(
            MemoryPlan::resolve(262144, ContextSize::Fixed(16385), 1 << 30, binding, Some(b))
                .is_err()
        );
    }

    #[test]
    #[ignore = "requires Qwen3.8-27B Q3_K_S and Vulkan"]
    fn qwen38_text() -> Result<()> {
        let path = std::path::Path::new(Model::Qwen38Dense.default_dir());
        let mut engine = DenseEngine::load(NativeCheckpoint::open(path)?, ContextSize::Fixed(128))?;
        for (question, answer) in [
            ("What is 17 + 25? Answer with just the number.", "42"),
            (
                "What is the capital of France? Answer in one word.",
                "Paris",
            ),
        ] {
            let report = engine.generate(&[("user", question)], 8)?;
            assert_eq!(report.output.trim(), answer);
            assert!(report.eos);
        }
        Ok(())
    }
}
