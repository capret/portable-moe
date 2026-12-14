//! Opt-in instrumentation. GPU timestamps ride along with the existing
//! readback so a profile never adds a queue wait. GPU and wall times overlap.
use serde::Serialize;
use std::time::Instant;
use wgpu::{
    Buffer, BufferDescriptor, BufferUsages, CommandEncoder, ComputePassTimestampWrites, Device,
    Features, QuerySet, QuerySetDescriptor, QueryType, Queue,
};

#[derive(Default, Clone, Serialize, Debug)]
pub struct Timings {
    pub batches: u64,
    pub fused_dispatches: u64,
    pub saved_compute_passes: u64,
    pub tokens: u64,
    pub route_readbacks: u64,
    pub result_readbacks: u64,
    pub readback_bytes: u64,
    pub uploaded_bytes: u64,
    pub upload_calls: u64,
    pub gpu_fills: u64,
    pub host_fills: u64,
    pub interleaved_fills: u64,
    pub expert_matrix_rows: u64,
    pub expert_matrix_tiles: u64,
    pub expert_matrix_pairs: u64,
    pub cpu_experts: u64,
    pub cpu_expert_ms: f64,
    pub cpu_result_bytes: u64,
    pub gpu_verify_batches: u64,
    pub gpu_verify_rows: u64,
    pub gpu_prompt_batches: u64,
    pub gpu_prompt_rows: u64,
    pub prompt_fences: u64,
    pub embedding_ms: f64,
    pub routing_ms: f64,
    pub staging_ms: f64,
    pub recording_ms: f64,
    pub submit_ms: f64,
    pub wait_and_map_ms: f64,
    pub selection_ms: f64,
    pub gpu: Option<GpuTimings>,
}

#[derive(Default, Clone, Serialize, Debug)]
pub struct GpuTimings {
    pub full_attention_ms: f64,
    pub recurrent_ms: f64,
    pub mixing_and_router_ms: f64,
    pub routed_experts_ms: f64,
    pub shared_and_combine_ms: f64,
    pub head_ms: f64,
}
#[derive(Default, Clone, Serialize, Debug)]
pub struct Profile {
    pub tokenize_ms: f64,
    pub prefill: Timings,
    pub decode: Timings,
}

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Recurrent,
    Mix,
    Attention,
    Routed,
    Shared,
    Head,
}

// A whole decode token may now share the final readback. Also allow for
// a pending CPU batch. Adaptive scheduling can reserve half of the slots
// for hot hits, so at minimum capacity each later wave holds four experts.
const MAX_PASSES: usize = super::LAYERS * 6 + 2 * super::EXPERTS / super::TOP + 6;
struct Queries {
    set: QuerySet,
    resolve: Buffer,
    period_ms: f64,
    pending: Vec<Stage>,
}

pub(super) struct Profiler {
    enabled: bool,
    queries: Option<Queries>,
    pub stats: Timings,
}

pub(super) fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

impl Profiler {
    pub fn host() -> Self {
        Self {
            enabled: true,
            queries: None,
            stats: Timings::default(),
        }
    }
    pub fn new(device: &Device, queue: &Queue, enabled: bool) -> Self {
        let queries =
            (enabled && device.features().contains(Features::TIMESTAMP_QUERY)).then(|| {
                let set = device.create_query_set(&QuerySetDescriptor {
                    label: Some("stage times"),
                    ty: QueryType::Timestamp,
                    count: (MAX_PASSES * 2) as u32,
                });
                let resolve = device.create_buffer(&BufferDescriptor {
                    label: Some("resolved times"),
                    size: Self::EXTRA_BYTES,
                    usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                Queries {
                    set,
                    resolve,
                    period_ms: queue.get_timestamp_period() as f64 / 1e6,
                    pending: Vec::with_capacity(MAX_PASSES),
                }
            });
        Self {
            enabled,
            queries,
            stats: Timings::default(),
        }
    }
    pub const EXTRA_BYTES: u64 = MAX_PASSES as u64 * 16;

    pub fn begin(&mut self) -> Option<Profile> {
        self.stats = Timings::default();
        if let Some(q) = &mut self.queries {
            q.pending.clear();
        }
        self.enabled.then(Profile::default)
    }
    pub fn has_gpu_timers(&self) -> bool {
        self.queries.is_some()
    }
    pub fn timestamps(&mut self, stage: Stage) -> Option<ComputePassTimestampWrites<'_>> {
        let q = self.queries.as_mut()?;
        let i = q.pending.len() as u32 * 2;
        assert!(q.pending.len() < MAX_PASSES);
        q.pending.push(stage);
        Some(ComputePassTimestampWrites {
            query_set: &q.set,
            beginning_of_pass_write_index: Some(i),
            end_of_pass_write_index: Some(i + 1),
        })
    }

    pub fn resolve(&mut self, encoder: &mut CommandEncoder, offset: u64) -> u64 {
        self.stats.readback_bytes += offset;
        let Some(q) = &self.queries else { return 0 };
        let n = q.pending.len() as u32 * 2;
        if n == 0 {
            return 0;
        }
        let bytes = n as u64 * 8;
        encoder.resolve_query_set(&q.set, 0..n, &q.resolve, 0);
        bytes
    }
    pub fn copy_timestamps(
        &self,
        encoder: &mut CommandEncoder,
        readback: &Buffer,
        offset: u64,
        bytes: u64,
    ) {
        let q = self.queries.as_ref().unwrap();
        encoder.copy_buffer_to_buffer(&q.resolve, 0, readback, offset, bytes);
    }
    pub fn collect(&mut self, bytes: &[u8]) {
        let Some(q) = &mut self.queries else { return };
        let g = self.stats.gpu.get_or_insert_default();
        for (stage, pair) in q.pending.drain(..).zip(bytes.chunks_exact(16)) {
            let start = u64::from_le_bytes(pair[..8].try_into().unwrap());
            let end = u64::from_le_bytes(pair[8..].try_into().unwrap());
            let total = match stage {
                Stage::Attention => &mut g.full_attention_ms,
                Stage::Recurrent => &mut g.recurrent_ms,
                Stage::Mix => &mut g.mixing_and_router_ms,
                Stage::Routed => &mut g.routed_experts_ms,
                Stage::Shared => &mut g.shared_and_combine_ms,
                Stage::Head => &mut g.head_ms,
            };
            *total += end.saturating_sub(start) as f64 * q.period_ms;
        }
    }
}
