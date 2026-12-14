import { useEffect, useState } from "react";

export type Message = {
  role: "user" | "assistant" | "system";
  content: string;
};
export type CachePolicy = "lru" | "adaptive";
type ExpertKernel = "standard" | "matrix";
export const kvLabels = { f32: "FP32", f16: "FP16", int8: "INT8", int4: "INT4" };
export type KvCache = keyof typeof kvLabels;
export const draftVocabLabels = {
  full: "Full",
  reduced: "Reduced",
  guarded: "Guarded",
};
export type DraftVocab = keyof typeof draftVocabLabels;
export type VerifyWindow = "full" | "adaptive";
export const prefillLabels = {
  standard: "Standard FP32",
  tiled: "Tiled FP32",
  f16: "Tiled FP16",
  matrix: "FP16 matrix",
};
type PrefillKernel = keyof typeof prefillLabels;
export type Job = {
  mode: "model" | "expert";
  prompt?: string;
  messages?: Message[];
  max_tokens?: number;
  temperature?: number;
  session_id?: string | null;
  cache_prompt?: boolean;
  cache_policy?: CachePolicy;
  expert_kernel?: ExpertKernel;
  cpu_expert_layers?: number;
  draft?: number | "auto";
  draft_vocab?: DraftVocab;
  verify_window?: VerifyWindow;
  profile?: boolean;
};
export type Timing = {
  cache_n: number;
  prompt_n: number;
  predicted_n: number;
  prompt_ms: number;
  predicted_ms: number;
  prompt_per_second: number;
  predicted_per_second: number;
};
export type Sample = {
  adapter: string;
  batch: number;
  max_abs_error: number;
  median_ms: number;
  p95_ms: number;
  packed_bytes: number;
  samples: number;
};
export type StageTimes = {
  batches: number;
  route_readbacks: number;
  result_readbacks?: number;
  gpu_fills?: number;
  cpu_experts?: number;
  cpu_expert_ms?: number;
  cpu_result_bytes?: number;
  gpu_prompt_batches?: number;
  gpu_prompt_rows?: number;
  prompt_fences?: number;
  gpu_verify_batches?: number;
  gpu_verify_rows?: number;
  readback_bytes: number;
  uploaded_bytes: number;
  embedding_ms: number;
  routing_ms: number;
  staging_ms: number;
  recording_ms: number;
  submit_ms: number;
  wait_and_map_ms: number;
  selection_ms: number;
  gpu: null | {
    full_attention_ms: number;
    recurrent_ms: number;
    mixing_and_router_ms: number;
    routed_experts_ms: number;
    shared_and_combine_ms: number;
    head_ms: number;
  };
};
export type Profile = {
  prefill: StageTimes;
  decode: StageTimes;
  tokenize_ms: number;
};
export type AutoDraftStats = {
  greedy_steps: number;
  draft_batches: number;
  fallbacks: number;
  retries: number;
  last_drafted: boolean | null;
  greedy_ms_per_token: number | null;
  draft_ms_per_token: number | null;
};
type NativeReport = {
  shared_steps?: number;
  reused_draft_steps?: number;
  reused_draft_tokens?: number;
  borrowed_rows?: number;
  kv_cache?: KvCache;
  kv_bytes_per_session?: number;
  expert_kernel?: ExpertKernel;
  expert_matrix_rows?: number;
  expert_matrix_tiles?: number;
  expert_matrix_pairs?: number;
  cpu_expert_layers?: number;
  cpu_experts?: number;
  cpu_expert_ms?: number;
  cpu_result_bytes?: number;
  cache_layout?: "uniform" | "profiled" | "resident" | "tiered";
    overlap_transfers?: boolean;
  neural_draft?: boolean;
  auto_draft?: AutoDraftStats;
  draft_ms?: number;
  draft_vocab?: DraftVocab;
  draft_vocab_rows?: number;
  draft_calls?: number;
  batched_draft_calls?: number;
  verify_window?: VerifyWindow;
  trimmed_blocks?: number;
  skipped_proposals?: number;
  decode_rows?: number;
  decode_windows?: number[];
  fused_dispatches?: number;
  saved_compute_passes?: number;
  prepared_buffers?: number;
  recorded_ahead?: number;
  prepare_ms?: number;
  short_windows?: boolean;
  draft_reduced_calls?: number;
  state_commits?: number;
  state_repairs?: number;
  prefill_kernel?: PrefillKernel;
  tiled_prompt_tokens?: number;
  delta_prompt_tokens?: number;
  gpu_prompt_batches?: number;
  gpu_prompt_rows?: number;
  prefill_route_readbacks?: number;
  prefill_readback_bytes?: number;
  prefill_gpu_fills?: number;
  interleaved_fills?: number;
  cache_policy?: CachePolicy;
  decode_hits?: number;
  decode_misses?: number;
  decode_uploaded_bytes?: number;
  gpu_verify_batches?: number;
  gpu_verify_rows?: number;
  decode_route_readbacks?: number;
  profile?: Profile;
  prefill_layer?: number;
  prompt_tokens: number;
  cached: number;
  cross_session_prefix?: boolean;
  processed: number;
  hits: number;
  misses: number;
  uploaded_bytes: number;
  proposed: number;
  accepted: number;
  replays: number;
};
export type Run = {
  slot?: number | null;
  queuePosition?: number;
  native: NativeReport | null;
  id: number;
  mode: Job["mode"];
  started: number;
  elapsed_ms: number | null;
  model: string;
  input: Job | null;
  prompt: string;
  output: string;
  error: string | null;
  cancelled: boolean;
  timings: Timing | null;
  samples: Sample[];
};
export type RequestRow = {
  task: number;
  slot: number;
  time: number;
  prompt: number;
  output: number;
  prefill: number;
  decode: number;
  elapsed: number;
};
export type Point = {
  time: number;
  decode: number;
  prefill: number;
  gpu: number;
  cpu: number;
  vram: number;
  watts: number;
  temp: number;
  disk: number;
};
type Slot = {
  id: number;
  task: number;
  ctx: number;
  busy: boolean;
  tokens: number;
  processed: number;
  cached: number;
  speculative: boolean;
  decoded: number;
};
type Hardware = {
  gpu: string;
  driver: string;
  gpu_load: number;
  vram: number;
  vram_total: number;
  shared: number;
  temperature: number;
  hotspot: number;
  power: number;
  core_clock: number;
  memory_clock: number;
  cpu: string;
  cpu_load: number;
  ram_free: number;
  ram_total: number;
  disk_read: number;
  disk_write: number;
};
export type State = {
  native: {
    checkpoints?: { name: string; bytes: number; architecture: string; supports_kv_migration: boolean }[];
    checkpoint?: string | null;
    max_running?: number;
    automatic_running?: boolean;
    target_rows?: number | "auto";
    supports_auto_rows?: boolean;
    max_target_rows?: number;
    batch_drafts?: boolean;
    draft_head?: "separate" | "paired" | "gpu";
    active_draft_head?: "separate" | "paired" | "gpu" | null;
    pool?: {
      page_tokens: number;
      capacity_pages: number;
      mapped_pages: number[];
      reserved_pages: number[];
      backed_pages: number;
      backed_bytes: number;
      bytes_per_page?: number;
      gpu_capacity_pages?: number;
      gpu_backed_bytes?: number;
      host_backed_bytes?: number;
      host_mapped_pages?: number;
      prefixes?: { copies: number; tokens: number; bytes: number } | null;
      elastic?: {
        base_slots: number;
        bonus_slots: number;
        peak_bonus_slots: number;
        borrowed_bytes: number;
        expansions: number;
        contractions: number;
        evicted: number;
        copy_bytes: number;
        resize_ms: number;
        allocation_skips: number;
      } | null;
      migration?: {
        rounds: number;
        sparse_rows: number;
        feedback_bytes: number;
        promotions: number;
        demotions: number;
        transfer_bytes: number;
        last_gpu_fraction: number | null;
      } | null;
      peak_pages: number;
      reclaimed_pages: number;
      shared_steps: number;
      draft_batches?: number;
      batched_drafts?: number;
      draft_head_pairs?: number;
      draft_readback_bytes?: number;
      shared_rows: number;
      target_rows?: number;
      target_capacity?: number;
      peak_rows?: number;
      wide_steps?: number;
      adaptive_rows?: {
        phase: "idle" | "baseline" | "probe" | "wide" | "cooldown";
        ready: number;
        acceptance: number | null;
        baseline_ms_per_token: number | null;
        wide_ms_per_token: number | null;
        probes: number;
        promotions: number;
        fallbacks: number;
        transfer_stops?: number;
        last_trial: {
          ready: number;
          baseline_ms_per_token: number;
          wide_ms_per_token: number;
          acceptance: number | null;
          kept: boolean;
          baseline_bytes_per_token?: number;
          wide_bytes_per_token?: number;
          transfer_stop?: boolean;
        } | null;
      } | null;
    } | null;
    kv_cache?: KvCache;
    kv_bytes_per_token?: Record<KvCache, number>;
    kv_host_mib?: number;
    kv_migration?: boolean;
    elastic_experts?: boolean;
    share_prefixes?: boolean;
    kv_bytes_per_session?: number;
    context_length?: number | null;
    context_plan?: {
      private_bytes_per_slot?: number;
      automatic: boolean;
      tokens: number;
      rows: number;
      model_limit: number;
      binding_limit: number;
      attention_bytes: number;
      gpu_rows?: number;
      host_attention_bytes?: number;
      attention_reserve_bytes?: number;
      available_bytes: number | null;
      auto_budget_bytes: number | null;
    } | null;
    session_capacity?: number;
    extra_session_bytes?: number;
    slots: number;
    requested_slots?: number | "adaptive" | "auto";
    reserve_mib?: number | null;
    expert_host_mib?: number | null;
    cache_runtime?: {
      active_slots: number;
      stream_bytes: number;
      stream_hits: number;
      gguf_reads: number;
      stream_evictions: number;
      checks: number;
      unavailable: number;
      last_free_bytes: number | null;
      shrink_slots: number;
      restored_slots: number;
      allocation_skips: number;
      unmet_bytes: number;
    } | null;
    cache_plan?: {
      adaptive?: boolean;
      gpu_route_layers?: number;
      stream_cache_bytes?: number;
      total_slots: number;
      pool_bytes: number;
      host_bank_bytes?: number;
      resident_layers?: number;
      reserve_mib: number | null;
      retries: number;
      headroom_bytes: number | null;
    } | null;
    supports_tiered?: boolean;
    cache_layout?: "uniform" | "profiled" | "resident" | "tiered";
    overlap_transfers?: boolean;
    prefill_batch?: number;
    dflash?: boolean;
    draft_vocab?: DraftVocab;
    verify_window?: VerifyWindow;
    supports_auto_draft?: boolean;
    supports_cpu_experts?: boolean;
    prefill_kernel?: PrefillKernel;
    expert_kernel?: ExpertKernel;
    short_windows?: boolean;
    gpu_route_layers?: number;
    prefill_routing?: "cpu" | "gpu" | "auto";
    cache_policy?: CachePolicy;
    layers: {
      capacity?: number;
      resident: number[];
      latest: number[];
      counts: number[];
      hits: number;
      misses: number;
      cpu_experts?: number;
    }[];
  } | null;
  engine: {
    managed: boolean;
    wanted: boolean;
    running: boolean;
    port: number;
    started: number | null;
    error: string | null;
    requests: RequestRow[];
    completed: number;
    cache_prompts: number | null;
    cache_mib: number | null;
    placement: {
      layers: Record<string, string>;
      overrides: Record<string, string>;
      experts: number;
      selected: number;
      count: number;
    };
  };
  hardware: Hardware | null;
  series: Point[];
  history: Run[];
  active: Run | null;
  secondary?: Run | null;
  additional?: Run[];
  waiting?: Run[];
  expert_available: boolean;
  upstream: {
    model: string | null;
    meta: { n_ctx: number; ftype: string; size: number } | null;
    slots: Slot[];
    slot_count: number;
    busy_slots: number;
    queued: number;
    prompt_total: number;
    generated_total: number;
    cached: number;
    prompt_seconds: number;
    decode_seconds: number;
    decode_rate: number;
    prefill_rate: number;
    drafts: number;
    accepted: number;
  };
};

export async function post(endpoint: string, body: unknown) {
  const response = await fetch("/api/" + endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(await response.text());
  return response;
}

export async function start(job: Job): Promise<number> {
  return (await (await post("runs", job)).json()).id;
}
export function useTelemetry() {
  const [state, setState] = useState<State>();
  const [logs, setLogs] = useState<string[]>([]);
  const [online, setOnline] = useState(true);
  useEffect(() => {
    let closed = false,
      timer = 0,
      lastLog = 0;
    async function read() {
      let fast = false;
      try {
        const response = await fetch("/api/state", {
          signal: AbortSignal.timeout(5000),
        });
        if (!response.ok) throw Error();
        const snapshot: State = await response.json();
        if (closed) return;
        fast = !!snapshot.active || !!snapshot.waiting?.length;
        setState(snapshot);
        setOnline(true);
        if (Date.now() - lastLog > 900) {
          const log = await fetch("/api/logs", {
            signal: AbortSignal.timeout(3000),
          });
          if (log.ok) setLogs((await log.text()).split("\n").filter(Boolean));
          lastLog = Date.now();
        }
      } catch {
        if (!closed) setOnline(false);
      } finally {
        if (!closed) timer = window.setTimeout(read, fast ? 180 : 850);
      }
    }
    read();
    return () => {
      closed = true;
      clearTimeout(timer);
    };
  }, []);
  return { state, logs, online };
}
export const fmt = (value?: number | null, digits = 1) =>
  value == null || !Number.isFinite(value)
    ? "—"
    : value.toLocaleString("en-US", { maximumFractionDigits: digits });
export const gi = (bytes?: number | null) =>
  bytes == null ? "—" : fmt(bytes / 2 ** 30, 2) + " GiB";
export const time = (ms: number) =>
  new Date(ms).toLocaleTimeString("en-GB", { hour12: false });
export function duration(ms?: number | null) {
  if (ms == null) return "—";
  if (ms < 60000) return fmt(ms / 1000, 2) + " s";
  const mins = Math.floor(ms / 60000);
  return mins >= 60
    ? Math.floor(mins / 60) + "h " + (mins % 60) + "m"
    : mins + "m " + (Math.floor(ms / 1000) % 60) + "s";
}
export function activeRuns(s: State): Run[] {
  return [
    ...(s.active ? [s.active] : []),
    ...(s.secondary ? [s.secondary] : []),
    ...(s.additional ?? []),
  ];
}
export function inFlight(s: State): Run[] {
  return [
    ...activeRuns(s),
    ...(s.waiting ?? []).map((r, i) => ({ ...r, queuePosition: i+1 })),
  ];
}
export const status = (r: Run) =>
  r.queuePosition ? "Queued" :
  r.cancelled
    ? "Stopped"
    : r.error
      ? "Error"
      : r.elapsed_ms == null
        ? "Active"
        : "Complete";

export function rows(s: State): RequestRow[] {
  if (s.engine.managed) return s.engine.requests;
  return s.history
    .filter((r) => r.mode === "model" && r.timings && !r.error && !r.cancelled)
    .map((r) => ({
      task: r.id,
      slot: NaN,
      time: r.started,
      prompt: r.timings!.prompt_n,
      output: r.timings!.predicted_n,
      prefill: r.timings!.prompt_per_second,
      decode: r.timings!.predicted_per_second,
      elapsed: r.elapsed_ms!,
    }));
}
export function best(rows: RequestRow[], field: "decode" | "prefill") {
  const values = rows.map((r) => r[field]).filter(Number.isFinite);
  return values.length ? Math.max(...values) : undefined;
}
