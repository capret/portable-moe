//! Resolve the logical per-chat limit before compiling pipelines or allocating KV.
//! The memory estimate is a planning input. Expert sizing still measures the
//! device again after weights, sessions and routing banks have materialized.
use super::{
    CONTEXT, DRAFT_DIR, EXPERTS, KvCache, LAYERS, LoadOptions, budget,
    device::{BATCH, JOBS, STRIDE, TARGET_ROWS, VOCAB},
    draft,
    gguf::Checkpoint,
    layer,
};
use crate::gpu::Gpu;
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub(super) const PAGE: usize = 64;
const ATTENTION_LAYERS: usize = LAYERS / 4;
const SCORE_BASE: usize = 51_200;
// Positions are stored as exact integers in FP32, including the last increment.
const POSITION_LIMIT: usize = 1 << 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextSize {
    Fixed(usize),
    Auto,
}

impl Default for ContextSize {
    fn default() -> Self {
        Self::Fixed(CONTEXT)
    }
}

impl std::str::FromStr for ContextSize {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        if value == "auto" {
            return Ok(Self::Auto);
        }
        let n = value
            .parse::<usize>()
            .context("expected --context auto or a token count")?;
        ensure!(
            (PAGE..=POSITION_LIMIT).contains(&n),
            "expected --context auto or {PAGE}..{POSITION_LIMIT} tokens"
        );
        Ok(Self::Fixed(n))
    }
}

impl ContextSize {
    pub fn fixed(self) -> Option<usize> {
        match self {
            Self::Fixed(n) => Some(n),
            Self::Auto => None,
        }
    }
}

/// The maximum number of live sequences sharing one target pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Concurrency {
    Auto,
    #[default]
    Single,
    Fixed(usize),
}

impl std::str::FromStr for Concurrency {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "1" => Ok(Self::Single),
            _ => match value.parse::<usize>() {
                Ok(n @ 2..=BATCH) => Ok(Self::Fixed(n)),
                _ => anyhow::bail!("expected --max-running auto or 1..{BATCH}"),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct ContextPlan {
    pub running_slots: usize,
    pub automatic_slots: bool,
    /// Private recurrent state, journals and optional DFlash rings.
    pub private_bytes_per_slot: u64,
    pub automatic: bool,
    /// Logical prompt + answer token limit, per conversation.
    pub tokens: usize,
    /// Physical capacity rounded up to a whole KV page.
    pub rows: usize,
    pub model_limit: usize,
    pub binding_limit: usize,
    /// Total across resident conversations, including the sparse indexer.
    pub attention_bytes: u64,
    /// Split point in each arena. The remaining rows live in host-visible storage.
    pub gpu_rows: usize,
    pub host_attention_bytes: u64,
    /// Device budget charged for the arena, including one layer during pooled growth.
    pub attention_reserve_bytes: u64,
    pub available_bytes: Option<u64>,
    /// None with automatic sizing means no usable memory telemetry.
    pub auto_budget_bytes: Option<u64>,
}

/// Small contexts reuse the normal attention scores. When the complete pool
/// list would overwrite expert jobs, put it after the output scratch instead.
pub(super) struct Scratch {
    pub output_rows: usize,
    pub table_words: usize,
    pub prefill: usize,
    pub score_base: usize,
    pub score_stride: usize,
    pub words: usize,
}

impl Scratch {
    pub fn new(rows: usize, binding: usize, slots: usize) -> Self {
        let table_words = slots * (rows / PAGE);
        let pools = rows / 4;
        let tail = if pools > JOBS - SCORE_BASE { pools } else { 0 };
        // Only pooled engines with multiple slots can verify a wide window.
        // Preserve the 8-row path when a small binding cannot hold both arrays.
        let available = (binding / 4).saturating_sub(table_words);
        let output_rows = [TARGET_ROWS, 24, 16]
            .into_iter()
            .find(|&n| slots * BATCH >= n && available >= n * (VOCAB + STRIDE + tail))
            .unwrap_or(BATCH);
        let max = available.saturating_sub(output_rows * VOCAB) / (STRIDE + tail);
        let prefill = super::MAX_PREFILL.min(max / 4 * 4);
        let end = prefill * STRIDE + output_rows * VOCAB;
        Self {
            output_rows,
            table_words,
            prefill,
            score_base: if tail == 0 { SCORE_BASE } else { end },
            score_stride: if tail == 0 { STRIDE } else { tail },
            words: end + prefill * tail,
        }
    }
}

#[derive(Clone, Copy)]
struct Limits {
    pooled: bool,
    model: usize,
    binding: usize,
    available: Option<u64>,
    // Non-attention allocations including the minimum expert pool.
    fixed: u64,
    reserve: u64,
    sessions: usize,
    kv: KvCache,
    host_mib: u32,
    discrete: bool,
}

impl Limits {
    // Fix the context goal first. Extra live slots may use only the
    // remaining headroom, including their own map and private buffers.
    fn plan(self, request: ContextSize, mode: Concurrency, per_slot: u64) -> Result<ContextPlan> {
        let auto = mode == Concurrency::Auto;
        let count = match mode {
            Concurrency::Single => self.sessions,
            Concurrency::Fixed(n) => {
                ensure!(
                    (2..=BATCH).contains(&n),
                    "expected 2..{BATCH} continuous slots"
                );
                n
            }
            Concurrency::Auto => 1,
        };
        let sized = |n: usize| Self {
            sessions: n,
            fixed: self.fixed + n as u64 * per_slot,
            ..self
        };
        let mut plan = sized(count).resolve(request)?;
        if auto && let Some(free) = self.available {
            // Check the same scratch and growth estimates used for loading.
            // Keep the user's reserve intact when expanding beyond one slot.
            let safe = free.saturating_sub(self.reserve);
            for n in 2..=BATCH.min(plan.rows / PAGE) {
                let extra = Self {
                    available: Some(safe),
                    ..sized(n)
                };
                if extra.resolve(ContextSize::Fixed(plan.tokens)).is_err() {
                    break;
                }
                plan.running_slots = n;
            }
        }
        plan.automatic_slots = auto;
        plan.private_bytes_per_slot = per_slot;
        Ok(plan)
    }

    fn resolve(self, request: ContextSize) -> Result<ContextPlan> {
        ensure!(
            self.model >= PAGE,
            "missing or invalid model context length"
        );
        let arenas = if self.pooled { 1 } else { self.sessions };
        let per_binding = self.binding / self.kv.attention_bytes(PAGE);
        let page_bytes = (self.kv.attention_bytes_per_token() * PAGE * arenas) as u64;
        // The host allowance applies across all arenas. Each layer gets two
        // independent bindings, so each tier must respect its own limit.
        let host_pages =
            ((u64::from(self.host_mib) << 20) / page_bytes).min(per_binding as u64) as usize;
        ensure!(
            self.host_mib == 0 || host_pages > 0,
            "host KV budget is smaller than one page per arena (need at least {} MiB)",
            page_bytes.div_ceil(1 << 20)
        );
        let binding_limit = (per_binding + host_pages) * PAGE;
        let limit = binding_limit.min(self.model).min(POSITION_LIMIT);
        ensure!(
            limit >= PAGE,
            "device storage binding cannot hold one KV page"
        );
        let attention = |rows| {
            self.kv.attention_bytes(rows) as u64
                * (ATTENTION_LAYERS * if self.pooled { 1 } else { self.sessions }) as u64
        };
        // Keep at least one GPU page. This also ensures both bindings are
        // valid on adapters with very small limits. UMA charges both tiers.
        let gpu_rows = |rows: usize| rows.saturating_sub(host_pages * PAGE).max(PAGE);
        let capacity = |rows| {
            let bytes = attention(if self.discrete { gpu_rows(rows) } else { rows });
            if self.pooled {
                bytes + bytes / ATTENTION_LAYERS as u64
            } else {
                bytes
            }
        };
        let scratch = |rows| {
            Scratch::new(
                rows,
                self.binding,
                if self.pooled { self.sessions } else { 0 },
            )
        };
        let payload = |rows| {
            let s = scratch(rows);
            capacity(rows) + (s.words + s.table_words) as u64 * 4
        };
        let mut auto_budget_bytes = None;
        let tokens = match request {
            ContextSize::Fixed(n) => {
                ensure!(
                    (PAGE..=self.model.min(POSITION_LIMIT)).contains(&n),
                    "requested {n} context tokens outside supported range {PAGE}..{} (model limit {})",
                    self.model.min(POSITION_LIMIT),
                    self.model
                );
                ensure!(
                    n <= binding_limit,
                    "requested {n} context tokens exceed the device storage binding limit of {binding_limit} tokens with {:?} KV",
                    self.kv
                );
                n
            }
            ContextSize::Auto => match self.available {
                None => CONTEXT.min(limit),
                Some(available) => {
                    // Charge all shared scratch first. Share the surplus between
                    // longer contexts and expert residency / allocator overhead.
                    let base = scratch(PAGE).words as u64 * 4;
                    let spare = available.saturating_sub(self.fixed + self.reserve + base);
                    let budget = spare / 2;
                    auto_budget_bytes = Some(budget);
                    // With two tiers, page cost changes at the split. Include
                    // the map and worst-case extra QSA workspace on the GPU.
                    let fits = |pages: usize| {
                        let rows = pages * PAGE;
                        let tail = if rows / 4 > JOBS - SCORE_BASE {
                            (rows * super::MAX_PREFILL) as u64
                        } else {
                            0
                        };
                        capacity(rows) + scratch(rows).table_words as u64 * 4 + tail <= budget
                    };
                    let mut pages = 0;
                    let mut upper = limit.div_ceil(PAGE);
                    while pages < upper {
                        let mid = (pages + upper).div_ceil(2);
                        if fits(mid) {
                            pages = mid;
                        } else {
                            upper = mid - 1;
                        }
                    }
                    ensure!(
                        pages > 0,
                        "not enough GPU memory for automatic context sizing. Reduce --slots or choose a smaller KV format if available"
                    );
                    (pages * PAGE).min(limit)
                }
            },
        };
        let rows = tokens.next_multiple_of(PAGE);
        ensure!(
            scratch(rows).prefill >= BATCH,
            "device storage binding too small for batch scratch"
        );
        if let Some(free) = self.available {
            ensure!(
                payload(rows) + self.fixed <= free,
                "estimated model, scratch, cache and {} chat(s) need {} MiB for {tokens} tokens, only {} MiB available. Reduce --context or --slots, or choose a smaller KV format if available",
                self.sessions,
                (payload(rows) + self.fixed).div_ceil(1 << 20),
                free >> 20
            );
        }
        Ok(ContextPlan {
            running_slots: if self.pooled { self.sessions } else { 1 },
            automatic_slots: false,
            private_bytes_per_slot: 0,
            automatic: request == ContextSize::Auto,
            tokens,
            rows,
            model_limit: self.model,
            binding_limit,
            attention_bytes: attention(rows),
            gpu_rows: gpu_rows(rows),
            host_attention_bytes: attention(rows - gpu_rows(rows)),
            attention_reserve_bytes: capacity(rows),
            available_bytes: self.available,
            auto_budget_bytes,
        })
    }
}

pub(super) fn binding_bytes(gpu: &Gpu) -> usize {
    let limits = gpu.raw_device.limits();
    limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size) as usize
}

impl ContextPlan {
    pub(super) fn for_load(
        gpu: &Gpu,
        weights: &Checkpoint,
        options: LoadOptions,
        multiple: bool,
        mode: Concurrency,
    ) -> Result<Self> {
        if options.kv_host_mib > 0 {
            ensure!(
                gpu.raw_device
                    .features()
                    .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
                    && gpu.raw_device.limits().max_storage_buffers_per_shader_stage >= 4,
                "host KV requires mappable storage and four storage bindings. Set --kv-host-mib 0 on this adapter"
            );
        }
        let pooled = mode != Concurrency::Single;
        let sessions = if multiple { 2 } else { 1 };
        let recurrent = (0..LAYERS)
            .filter(|i| i % 4 != 3)
            .map(|i| (layer::LIVE_WORDS + layer::journal_words(i == 1)) * 4)
            .sum::<usize>();
        let mut per_slot = recurrent as u64;
        let capacities = super::layout::Placement::new(
            options.cache_layout,
            options.gpu_layers,
            options.expert_host_mib,
        )
        .with_widths(weights.widths)
        .capacities(options.slots.minimum())?;
        let mut fixed = weights.dense_bytes() + weights.widths.pool_bytes(&capacities);
        if options.dflash {
            // Conservatively charge the entire file, including CPU codebooks.
            fixed += std::fs::metadata(Path::new(DRAFT_DIR).join("model.safetensors"))?.len();
            per_slot += (draft::TAPS.len() * options.kv_cache.draft_bytes()) as u64;
        }
        if !gpu.discrete() {
            let banks: u64 = capacities[..options.gpu_layers]
                .iter()
                .enumerate()
                .filter(|(_, n)| **n < EXPERTS)
                .map(|(i, _)| weights.widths.bank(i))
                .sum();
            let host = options
                .expert_host_mib
                .map_or(banks, |m| (u64::from(m) << 20).min(weights.widths.total()));
            fixed += host;
        }
        let sample = gpu.memory_budget();
        let available = sample.map(|b| b.available());
        Limits {
            pooled,
            model: weights.context_length,
            binding: binding_bytes(gpu),
            available,
            fixed,
            sessions,
            kv: options.kv_cache,
            host_mib: options.kv_host_mib,
            discrete: gpu.discrete(),
            reserve: (u64::from(options.slots.reserve(options.reserve_mib, sample)) << 20)
                + budget::PAD,
        }
        .plan(options.context, mode, per_slot)
    }

    #[cfg(test)]
    pub(super) fn fixture(gpu: &Gpu, kv: KvCache, tokens: usize) -> Self {
        Limits {
            pooled: false,
            model: tokens,
            binding: binding_bytes(gpu),
            available: None,
            fixed: 0,
            reserve: 0,
            sessions: 1,
            host_mib: 0,
            discrete: true,
            kv,
        }
        .resolve(ContextSize::Fixed(tokens))
        .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ContextSize::{Auto, Fixed};

    #[test]
    fn shared_output_scratch_respects_binding_and_sequence_count() {
        let small = Scratch::new(8192, 16 << 20, 8);
        assert_eq!(small.output_rows, BATCH);
        assert!(small.prefill >= BATCH && (small.words + small.table_words) * 4 <= 16 << 20);
        assert_eq!(Scratch::new(8192, 128 << 20, 1).output_rows, BATCH);
        assert_eq!(Scratch::new(8192, 128 << 20, 2).output_rows, 16);
        assert_eq!(Scratch::new(8192, 128 << 20, 3).output_rows, 24);
        assert_eq!(Scratch::new(8192, 32 << 20, 8).output_rows, 16);
        let wide = Scratch::new(8192, 128 << 20, 8);
        assert_eq!(wide.output_rows, TARGET_ROWS);
        assert!(wide.prefill >= TARGET_ROWS);
        assert_eq!(wide.words, wide.prefill * STRIDE + TARGET_ROWS * VOCAB);
        assert!((wide.words + wide.table_words) * 4 <= 128 << 20);
    }

    #[test]
    fn shared_attention_has_one_budget_and_two_page_maps() {
        let pooled = Limits {
            pooled: true,
            ..limits()
        }
        .resolve(Fixed(33011))
        .unwrap();
        let pair = Limits {
            sessions: 2,
            ..limits()
        }
        .resolve(Fixed(33011))
        .unwrap();
        assert_eq!(pair.attention_bytes, pooled.attention_bytes * 2);
        for binding in [128 << 20, 256 << 20, 1 << 30] {
            let scratch = Scratch::new(pooled.rows, binding, 2);
            assert_eq!(scratch.table_words, 2 * 33011usize.div_ceil(PAGE));
            assert!((scratch.words + scratch.table_words) * 4 <= binding);
            assert!(scratch.prefill >= BATCH);
        }
    }

    fn limits() -> Limits {
        Limits {
            pooled: false,
            model: 1 << 20,
            binding: 1 << 30,
            available: Some(12 << 30),
            fixed: 6 << 30,
            reserve: 1 << 30,
            sessions: 1,
            host_mib: 0,
            discrete: true,
            kv: KvCache::F16,
        }
    }

    #[test]
    fn host_budget_is_shared_and_respects_bindings_and_uma() -> Result<()> {
        let local = limits();
        let host = Limits {
            host_mib: 128,
            ..local
        };
        let extended = host.resolve(Auto)?;
        let base = local.resolve(Auto)?;
        assert!(extended.tokens > base.tokens);
        assert_eq!(extended.gpu_rows, base.rows);
        assert!(extended.host_attention_bytes <= 128 << 20);
        assert_eq!(extended.attention_reserve_bytes, base.attention_bytes);
        let pair = Limits {
            sessions: 2,
            ..host
        }
        .resolve(Fixed(8192))?;
        assert!(pair.host_attention_bytes <= 128 << 20);
        assert_eq!(
            pair.attention_bytes,
            pair.host_attention_bytes + pair.attention_reserve_bytes
        );
        let pooled = Limits {
            sessions: 4,
            pooled: true,
            ..host
        }
        .resolve(Fixed(8192))?;
        assert!(pooled.host_attention_bytes <= 128 << 20);
        assert_eq!(
            pooled.attention_reserve_bytes,
            (pooled.attention_bytes - pooled.host_attention_bytes) * 11 / 10
        );
        let uma = Limits {
            discrete: false,
            ..host
        }
        .resolve(Auto)?;
        assert_eq!(uma.tokens, base.tokens);
        assert_eq!(uma.attention_reserve_bytes, uma.attention_bytes);
        let small = Limits {
            binding: 128 << 20,
            host_mib: u32::MAX,
            ..local
        };
        let split = small.resolve(Auto)?;
        assert_eq!(
            split.binding_limit,
            2 * (small.binding / small.kv.attention_bytes(PAGE)) * PAGE
        );
        assert!(small.resolve(Fixed(split.binding_limit + 1)).is_err());
        assert_eq!(small.resolve(Fixed(PAGE))?.host_attention_bytes, 0);
        assert!(
            Limits {
                host_mib: 1,
                ..local
            }
            .resolve(Auto)
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn automatic_concurrency_preserves_context_and_reserve() -> Result<()> {
        let base = Limits {
            pooled: true,
            fixed: 0,
            available: Some(5 << 30),
            ..limits()
        };
        let plan = |l: Limits, tokens| l.plan(Fixed(tokens), Concurrency::Auto, 1 << 30);
        let p = plan(base, 8192)?;
        assert_eq!((p.running_slots, p.tokens), (3, 8192));
        assert!(p.automatic_slots);
        assert_eq!(
            plan(
                Limits {
                    available: None,
                    ..base
                },
                8192
            )?
            .running_slots,
            1
        );
        assert_eq!(plan(base, PAGE)?.running_slots, 1);
        assert_eq!(
            plan(
                Limits {
                    available: Some(16 << 30),
                    ..base
                },
                8192
            )?
            .running_slots,
            BATCH
        );
        assert!(
            base.plan(Fixed(8192), Concurrency::Fixed(BATCH + 1), 0)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn exact_limit_with_padded_pages() -> Result<()> {
        assert_eq!(ContextSize::default(), Fixed(8192));
        assert_eq!("auto".parse::<ContextSize>()?, Auto);
        for bad in ["0", "1", "63", "-1", "1.0", "99999999999999999999"] {
            assert!(bad.parse::<ContextSize>().is_err());
        }
        let p = limits().resolve("33011".parse()?)?;
        assert_eq!((p.tokens, p.rows), (33_011, 33_024));
        assert_eq!(p.attention_bytes, 33_024 * 2688 * 10);
        let int8 = Limits {
            kv: KvCache::Int8,
            ..limits()
        };
        assert_eq!(
            int8.resolve(Fixed(33_011))?.attention_bytes,
            33_024 * 1728 * 10
        );
        assert!(int8.resolve(Auto)?.tokens > limits().resolve(Auto)?.tokens);
        assert!(!p.automatic);
        assert!(limits().resolve(Fixed(usize::MAX)).is_err());
        assert!(
            Limits {
                model: 0,
                ..limits()
            }
            .resolve(Auto)
            .is_err()
        );
        assert!(
            Limits {
                model: 4097,
                ..limits()
            }
            .resolve(Fixed(4098))
            .is_err()
        );
        assert_eq!(
            Limits {
                model: 4097,
                ..limits()
            }
            .resolve(Auto)?
            .tokens,
            4097
        );
        Ok(())
    }

    #[test]
    fn auto_depends_on_budget_precision_and_conversations() -> Result<()> {
        let single = limits().resolve(Auto)?;
        let pair = Limits {
            sessions: 2,
            ..limits()
        }
        .resolve(Auto)?;
        let full = Limits {
            kv: KvCache::F32,
            ..limits()
        }
        .resolve(Auto)?;
        assert!(single.tokens > 32_768 && full.tokens < single.tokens);
        assert_eq!(pair.tokens, single.tokens / (2 * PAGE) * PAGE);
        for plan in [single, pair, full] {
            assert!(plan.attention_bytes <= plan.auto_budget_bytes.unwrap());
            assert_eq!(plan.tokens % PAGE, 0);
        }
        assert!(
            Limits {
                available: Some(7 << 30),
                ..limits()
            }
            .resolve(Auto)
            .is_err()
        );
        assert!(
            Limits {
                available: Some(7 << 30),
                ..limits()
            }
            .resolve(Fixed(65_536))
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn adapter_binding_and_no_telemetry() -> Result<()> {
        let small = || Limits {
            binding: 128 << 20,
            kv: KvCache::F32,
            ..limits()
        };
        let plan = small().resolve(Auto)?;
        assert_eq!(plan.tokens, plan.binding_limit);
        assert!(plan.tokens < 32768);
        assert!(small().resolve(Fixed(plan.tokens + 1)).is_err());
        let fallback = Limits {
            available: None,
            ..small()
        }
        .resolve(Auto)?;
        assert_eq!(fallback.tokens, CONTEXT);
        assert!(fallback.auto_budget_bytes.is_none());
        assert_eq!(
            Limits {
                available: None,
                model: 2048,
                ..small()
            }
            .resolve(Auto)?
            .tokens,
            2048
        );
        Ok(())
    }

    #[test]
    fn large_adapters_can_reach_the_checkpoint_limit() -> Result<()> {
        let binding = 3usize << 30;
        let plan = Limits {
            binding,
            available: Some(96 << 30),
            ..limits()
        }
        .resolve(Auto)?;
        assert_eq!(plan.tokens, 1 << 20);
        let layout = Scratch::new(plan.rows, binding, 0);
        assert_eq!(layout.score_stride, plan.rows / 4);
        assert_eq!(
            layout.score_base + layout.prefill * layout.score_stride,
            layout.words
        );
        assert!(layout.words * 4 <= binding);
        assert!(layout.score_base >= layout.prefill * STRIDE + BATCH * VOCAB);
        Ok(())
    }
}
