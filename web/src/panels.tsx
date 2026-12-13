import { useState, useRef, useEffect, type ReactNode } from "react";
import {
  Activity,
  ArrowDown,
  ArrowUpRight,
  Check,
  Clock3,
  Cpu,
  Gauge,
  HardDrive,
  Layers3,
  Play,
  Search,
  Wallet,
  Terminal,
  TriangleAlert,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  duration,
  draftVocabLabels,
  kvLabels,
  fmt,
  gi,
  prefillLabels,
  rows,
  time,
  best,
  type State,
  type Point,
} from "./lib/api";
import { Spark, Hint } from "./charts";

export function Stats({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl>
      {items.map(([label, value]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}
function Bars({ s }: { s: State }) {
  const items = rows(s).slice(0, 12).reverse();
  const peak = Math.max(
    1,
    ...items.map((x) => Math.max(x.prompt || 0, x.output || 0)),
  );
  return (
    <section className="panel block-panel">
      <div className="line">
        <h3>Tokens per request</h3>
        <div className="legend small">
          <span>
            <i className="dot purple" />
            Prompt
          </span>
          <span>
            <i className="dot green" />
            Generated
          </span>
        </div>
      </div>
      {!items.length ? (
        <p className="empty">Waiting for the first completion</p>
      ) : (
        <div className="bars">
          {items.map((r) => (
            <div
              key={r.task}
              title={
                "#" + r.task + " · " + r.prompt + " in / " + r.output + " out"
              }
            >
              <i style={{ height: ((r.prompt || 0) / peak) * 100 + "%" }} />
              <i style={{ height: ((r.output || 0) / peak) * 100 + "%" }} />
              <small>#{r.task}</small>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

export function Overview({
  s,
  openRequests,
  pricing,
}: {
  s: State;
  openRequests: () => void;
  pricing: () => void;
}) {
  const data = rows(s),
    u = s.upstream,
    last = data[0],
    a = s.active;
  const native = a?.native ?? s.history.find((r) => r.native)?.native;
  const plan = s.native?.cache_plan;
  const runtime = s.native?.cache_runtime;
  const routed = plan?.gpu_route_layers ?? s.native?.gpu_route_layers ?? 0;
  const pool = s.native?.pool;
  const sizing: [string, string][] = plan ? [
    ["Cache sizing", plan.adaptive ? (plan.headroom_bytes == null ? "Adaptive · Minimum fallback" : "Adaptive") : plan.reserve_mib == null ? "Fixed" : "Automatic"],
    ["Expert pool", fmt(runtime?.active_slots ?? plan.total_slots + (pool?.elastic?.bonus_slots ?? 0)) + " slots · " +
      gi(runtime ? runtime.active_slots * (plan.pool_bytes / plan.total_slots) : plan.pool_bytes + (pool?.elastic?.borrowed_bytes ?? 0))],
  ] : [];
  if (plan?.reserve_mib != null) {
    sizing.push(["VRAM reserve", fmt(plan.reserve_mib) + " MiB"]);
    if (plan.retries) sizing.push(["Allocation retries", fmt(plan.retries)]);
  }
  if (plan?.headroom_bytes != null) sizing.push(["Headroom at load", gi(plan.headroom_bytes)]);
  if (plan?.adaptive && runtime) {
    sizing.push(
      ["Idle budget checks", fmt(runtime.checks)],
      ["Free at last check", runtime.last_free_bytes == null ? "Unavailable" : gi(runtime.last_free_bytes)],
      ["Slots released / restored", fmt(runtime.shrink_slots) + " / " + fmt(runtime.restored_slots)],
    );
    if (runtime.unavailable) sizing.push(["Missing budget readings", fmt(runtime.unavailable)]);
    if (runtime.unmet_bytes) sizing.push(["Reserve shortfall", gi(runtime.unmet_bytes)]);
    if (runtime.allocation_skips) sizing.push(["Skipped pool changes", fmt(runtime.allocation_skips)]);
  }
  if (s.native?.expert_host_mib != null && runtime) {
    sizing.push(
      ["Expert RAM limit", fmt(s.native.expert_host_mib) + " MiB"],
      ["Stream cache used / limit", gi(runtime.stream_bytes) + " / " + gi(plan?.stream_cache_bytes ?? 0)],
      ["Stream hits / GGUF reads", fmt(runtime.stream_hits) + " / " + fmt(runtime.gguf_reads)],
      ["Stream evictions", fmt(runtime.stream_evictions)],
    );
  }
  const context = s.native?.context_plan;
  if (context?.host_attention_bytes && context.gpu_rows !== undefined) {
    sizing.push(
      ["GPU / host capacity", fmt(context.gpu_rows) + " / " + fmt(context.rows - context.gpu_rows) + " tokens" + (pool ? "" : " per chat")],
      ["Host KV + index capacity", fmt(context.host_attention_bytes / 2 ** 20, 2) + " MiB"],
    );
  }
  if (pool) {
    const occupied = pool.mapped_pages.reduce((a,b) => a+b, 0);
    const reserved = pool.reserved_pages.reduce((a,b) => a+b, 0);
    sizing.push(
      ["Shared KV + index", fmt(pool.backed_bytes / 2 ** 20, 2) + " MiB allocated"],
      ["KV pages · " + pool.page_tokens + " tokens", fmt(occupied) + " mapped · " + fmt(pool.backed_pages) + " allocated"],
      ["Reserved pages", fmt(reserved) + " / " + fmt(pool.capacity_pages)],
      ["Slots with KV pages", fmt(pool.mapped_pages.filter(n => n > 0).length) + " / " + fmt(pool.mapped_pages.length)],
      ["Reclaimed pages", fmt(pool.reclaimed_pages)],
      ["Shared decode", fmt(pool.shared_steps) + " steps · " + fmt(pool.shared_rows) + " rows"],
    );
  }
  const policy = native?.cache_policy ?? s.native?.cache_policy ?? "lru";
  const decoded = (native?.decode_hits ?? 0) + (native?.decode_misses ?? 0);
  return (
    <div className="overview">
      <div className="stack">
        <section className="panel">
          <div className="block-head">
            <h3>
              <Activity size={16} />
              Recent requests
            </h3>
            <button className="text-button" onClick={openRequests}>
              Inspect console runs <ArrowUpRight size={14} />
            </button>
          </div>
          <div className="queue">
            <span className={u.queued ? "amber" : ""}>
              {fmt(u.queued)} queued
            </span>
            <span>
              {fmt(u.busy_slots)} / {fmt(u.slot_count)} slots busy
            </span>
            {a ? (
              <b className="lime">
                {a.mode === "expert"
                  ? "Testing expert"
                  : a.output
                    ? "Generating · " + fmt(a.timings?.predicted_n) + " tokens"
                    : "Processing prompt"}
              </b>
            ) : null}
          </div>
          {data.length ? (
            <div className="scroll table-wrap">
              <table>
                <thead>
                  <tr>
                    {[
                      "Time",
                      "Task",
                      "Slot",
                      "Input",
                      "Output",
                      "Decode",
                      "Duration",
                    ].map((l) => (
                      <th key={l}>{l}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.map((r) => (
                    <tr key={r.task}>
                      <td>{time(r.time)}</td>
                      <td>#{r.task}</td>
                      <td>{fmt(r.slot)}</td>
                      <td>{fmt(r.prompt)}</td>
                      <td>{fmt(r.output)}</td>
                      <td className="lime">
                        {fmt(r.decode, 2)} <small>tok/s</small>
                      </td>
                      <td>{duration(r.elapsed)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="empty">
              Send a message in Chat or run a benchmark to collect timings.
            </p>
          )}
        </section>
        <Bars s={s} />
      </div>
      <section className="panel block-panel">
        <h3>
          <Clock3 size={16} />
          Last request
        </h3>
        <Stats
          items={[
            ["Prompt", fmt(last?.prompt) + " tokens"],
            ["Generated", fmt(last?.output) + " tokens"],
            ["Prefill", fmt(last?.prefill) + " tok/s"],
            ["Decode", fmt(last?.decode, 2) + " tok/s"],
            ["Duration", duration(last?.elapsed)],
          ]}
        />
        <hr />
        <h3>
          <Gauge size={16} />
          Best in history
        </h3>
        <Stats
          items={[
            ["Decode", fmt(best(data, "decode"), 2) + " tok/s"],
            ["Prefill", fmt(best(data, "prefill")) + " tok/s"],
          ]}
        />
        <hr />
        {s.native ? (
          <>
            <h3>Expert cache</h3>
            <Stats
              items={[
                ...sizing,
                ["Concurrent requests", s.native.automatic_running
                  ? (s.native.max_running ? fmt(s.native.max_running) + " · Auto" : "Auto on load")
                  : fmt(s.native.max_running ?? 1)],
                ...(pool && s.native.context_plan?.private_bytes_per_slot
                  ? [["Private state per slot", fmt(s.native.context_plan.private_bytes_per_slot / 2 ** 20, 2) + " MiB"] as [string, string]]
                  : []),
                [pool || s.native.automatic_running || (s.native.max_running ?? 1) > 1 ? "Shared context" : "Context per chat", s.native.context_length === null
                  ? "Auto on load"
                  : fmt(s.native.context_length) + " tokens" +
                    (s.native.context_plan?.automatic
                      ? s.native.context_plan.auto_budget_bytes == null ? " · Fallback" : " · Auto"
                      : "")],
                ...(s.native.context_plan
                  ? [["Model context limit", fmt(s.native.context_plan.model_limit) + " tokens"] as [string, string]]
                  : []),
                ["Cache layout", s.native.cache_layout === "tiered" ? "Tiered" : s.native.cache_layout === "resident" ? "Resident" : s.native.cache_layout === "profiled" ? "Profiled" : "Uniform"],
                ...(s.native.cache_plan?.host_bank_bytes != null ? [
                  ["Host expert banks", fmt(s.native.cache_plan.host_bank_bytes / 2 ** 30, 2) + " GiB"] as [string, string],
                  ["Fully resident layers", fmt(s.native.cache_plan.resident_layers ?? 0)] as [string, string],
                ] : []),
                ...(s.native.overlap_transfers !== undefined ? [
                  ["Prompt transfers", s.native.overlap_transfers ? "Overlap with scalar gate calculations" : "Separate"] as [string, string],
                ] : []),
                [pool ? "KV at full context" : "KV cache per chat", kvLabels[s.native.kv_cache ?? "f32"] +
                  (s.native.kv_bytes_per_session
                    ? " · " + fmt(s.native.kv_bytes_per_session / 2 ** 20, 2) + " MiB"
                    : "")],
                [
                  plan?.adaptive || s.native.cache_layout !== "uniform" ? "Average slots per layer" : "Slots per layer",
                  runtime ? fmt(runtime.active_slots / 40, 1) : fmt(s.native.slots),
                ],
                ...((plan?.adaptive || s.native.cache_layout !== "uniform") && s.native.layers.length
                  ? [["Layer capacity", Math.min(...s.native.layers.map(l => l.capacity ?? 0)) +
                    "–" + Math.max(...s.native.layers.map(l => l.capacity ?? 0)) + " slots"] as [string, string]] : []),
                ["GPU routing", `${routed} / 40 layers`],
                ["Decode kernels", s.native.short_windows ? "Short windows · experimental" : "Standard"],
                ...(native?.cpu_expert_layers
                  ? [["Hybrid decode", `${native.cpu_expert_layers} layers`] as [string, string],
                     ["CPU expert calls", fmt(native.cpu_experts)] as [string, string]]
                  : []),
                ["Prompt routing", !routed || s.native.slots < 64
                  ? "CPU"
                  : s.native.prefill_routing === "gpu" ? "GPU · experimental"
                  : s.native.prefill_routing !== "auto" ? "CPU"
                  : (routed === 40 || s.native.expert_host_mib != null) && (native?.expert_kernel ?? s.native.expert_kernel) === "matrix"
                    ? "Auto · GPU 9–63 and 512+ rows" : "Auto · GPU 9–63 rows"],
                ["Prefill kernel", prefillLabels[s.native.prefill_kernel ?? "standard"]],
                ...(s.native.expert_kernel === "matrix"
                  ? [
                      ["Prompt experts", native?.expert_kernel === "standard"
                        ? "Standard FP32" : "Matrix FP16"] as [string, string],
                      ["Matrix assignments", fmt(native?.expert_matrix_rows)] as [string, string],
                    ]
                  : []),
                ["Available drafter", s.native.dflash ? "DFlash 2" : "Prompt lookup"],
                ...(native?.draft_calls && native.batched_draft_calls !== undefined && native.shared_steps
                  ? [["Batched draft calls", fmt(native.batched_draft_calls) + " / " + fmt(native.draft_calls)] as [string, string]]
                  : []),
                ...(native?.draft_calls
                  ? [["Draft vocabulary", `${draftVocabLabels[native.draft_vocab ?? "full"]} · ${fmt(native.draft_vocab_rows)}`] as [string, string]]
                  : []),
                ...(native?.shared_steps && native.neural_draft
                  ? [["Draft reuse", fmt(native.reused_draft_tokens ?? 0) + " tokens · " +
                      fmt(native.reused_draft_steps ?? 0) + " passes"] as [string, string]]
                  : []),
                ["Eviction policy", policy === "adaptive" ? "Adaptive" : "LRU"],
                [
                  "Decode hit rate",
                  decoded ? fmt(100 * (native?.decode_hits ?? 0) / decoded, 1) + "%" : "—",
                ],
                ["Decode weight transfers", gi(native?.decode_uploaded_bytes)],
                ["Hits", fmt(native?.hits)],
                ["Uploads", native ? fmt(native.misses - (native.cpu_experts ?? 0)) : "—"],
                ["Weight transfers", gi(native?.uploaded_bytes)],
                [
                  "Drafts accepted",
                  fmt(native?.accepted) + " / " + fmt(native?.proposed),
                ],
                native?.state_commits == null
                  ? ["Replayed batches", fmt(native?.replays)]
                  : ["State commits", `${fmt(native.state_commits)} · ${fmt(native.state_repairs)} partial`],
                ...(native?.neural_draft && native.verify_window
                  ? [
                      ["Target decode rows", fmt(native.decode_rows)] as [string, string],
                      ["Proposals skipped", fmt(native.skipped_proposals)] as [string, string],
                    ]
                  : []),
              ]}
            />
          </>
        ) : (
          <>
            <h3>Prompt cache</h3>
            <Stats
              items={[
                ["Reused tokens", fmt(u.cached)],
                [
                  "Cache hit",
                  fmt((u.cached / (u.cached + u.prompt_total)) * 100) + "%",
                ],
                ["Saved prompts", fmt(s.engine.cache_prompts)],
                ["Cache size", fmt(s.engine.cache_mib) + " MiB"],
              ]}
            />
          </>
        )}
      </section>
      <section className="panel block-panel">
        <div className="line">
          <h3>
            <Layers3 size={16} />
            Server totals
          </h3>
          <button
            className="icon-action"
            aria-label="Calculate token costs"
            onClick={pricing}
          >
            <Wallet size={16} />
          </button>
        </div>
        <Stats
          items={[
            [
              "Requests served",
              fmt(s.engine.managed ? s.engine.completed : null),
            ],
            [
              s.native ? "Prompt tokens read" : "Prompt tokens",
              fmt(u.prompt_total),
            ],
            ["Generated tokens", fmt(u.generated_total)],
            [
              "Time reading",
              duration(
                u.prompt_seconds == null ? null : u.prompt_seconds * 1000,
              ),
            ],
            [
              "Time generating",
              duration(
                u.decode_seconds == null ? null : u.decode_seconds * 1000,
              ),
            ],
            ["Average prefill", fmt(u.prefill_rate) + " tok/s"],
            ["Average decode", fmt(u.decode_rate) + " tok/s"],
            [
              "Uptime",
              duration(s.engine.started ? Date.now() - s.engine.started : null),
            ],
          ]}
        />
        <hr />
        <h3>Runtime</h3>
        <Stats
          items={[
            ["Format", u.meta?.ftype || "—"],
            ["Model weights", gi(u.meta?.size)],
            ["Context", fmt(u.meta?.n_ctx)],
            [
              "Backend",
              s.native
                ? "Rust · wgpu"
                : s.engine.managed
                  ? "Vulkan"
                  : "llama.cpp",
            ],
            [
              s.native ? "Prompt tokens reused" : "Cached tokens",
              fmt(u.cached),
            ],
            ["Draft tokens", fmt(u.drafts)],
            ["Accepted", fmt(u.accepted)],
          ]}
        />
      </section>
    </div>
  );
}

export function Slots({ s }: { s: State }) {
  const pool = s.native?.pool;
  const adaptive = pool?.adaptive_rows;
  const trial = adaptive?.last_trial;
  const cost = (ms: number | null) => ms == null ? "—" : fmt(ms, 2) + " ms/token";
  const reserved = pool?.reserved_pages.reduce((a, b) => a + b, 0) ?? 0;
  const mapped = pool?.mapped_pages.reduce((a, b) => a + b, 0) ?? 0;
  return (
    <div className="cards">
      {pool && (
        <section className="panel block-panel">
          <div className="line">
            <h3><Layers3 size={16} /> Shared context</h3>
            <span className="pill">{fmt(s.upstream.queued)} queued</span>
          </div>
          <h4>Reserved capacity</h4>
          <Meter current={reserved} total={pool.capacity_pages} />
          <Stats items={[
            ["Reserved pages", fmt(reserved) + " / " + fmt(pool.capacity_pages)],
            ["Mapped pages", fmt(mapped) + " × " + pool.page_tokens + " tokens"],
            ["KV and sparse index", fmt(pool.backed_bytes / 2 ** 20, 2) + " MiB"],
            ...(pool.gpu_capacity_pages !== undefined && pool.gpu_capacity_pages < pool.capacity_pages ? [
              ["GPU allocation", fmt((pool.gpu_backed_bytes ?? 0) / 2 ** 20, 2) + " MiB"],
              ["Host allocation", fmt((pool.host_backed_bytes ?? 0) / 2 ** 20, 2) + " MiB"],
              ["Mapped host pages", fmt(pool.host_mapped_pages) + " / " + fmt(pool.capacity_pages - pool.gpu_capacity_pages)],
            ] as [string, string][] : []),
            ...(pool.prefixes ? [
              ["Cross-chat copies", fmt(pool.prefixes.copies)],
              ["Tokens reused across chats", fmt(pool.prefixes.tokens)],
              ["Checkpoint payload", fmt(pool.prefixes.bytes / 2 ** 20, 2) + " MiB"],
            ] as [string, string][] : []),
            ...(pool.elastic ? [
              ["Base expert slots", fmt(pool.elastic.base_slots)],
              ["Extra slots / peak", fmt(pool.elastic.bonus_slots) + " / " + fmt(pool.elastic.peak_bonus_slots)],
              ["Borrowed KV budget", fmt(pool.elastic.borrowed_bytes / 2 ** 20, 2) + " MiB"],
              ["Layer grows / shrinks", fmt(pool.elastic.expansions) + " / " + fmt(pool.elastic.contractions)],
              ["Experts evicted on resize", fmt(pool.elastic.evicted)],
              ["Expert data copied", fmt(pool.elastic.copy_bytes / 2 ** 20, 2) + " MiB"],
              ["Total resize time", fmt(pool.elastic.resize_ms, 2) + " ms"],
              ["Allocation skips", fmt(pool.elastic.allocation_skips)],
            ] as [string, string][] : []),
            ...(pool.migration ? [
              ["KV page promotions", fmt(pool.migration.promotions)],
              ["KV page demotions", fmt(pool.migration.demotions)],
              ["Migration traffic", fmt(pool.migration.transfer_bytes / 2 ** 20, 2) + " MiB"],
              ["Sampling rounds", fmt(pool.migration.rounds)],
              ["Sparse feedback", fmt(pool.migration.feedback_bytes / 1024, 2) + " KiB"],
              ["Last GPU read share (est.)", pool.migration.last_gpu_fraction == null
                ? "—" : fmt(100 * pool.migration.last_gpu_fraction, 1) + "%"],
            ] as [string, string][] : []),
            ...(pool.bytes_per_page && s.native?.kv_bytes_per_token && (s.native.kv_cache === "int8" || s.native.kv_cache === "int4") ? [
              ["Saved vs FP16 pages", fmt((s.native.kv_bytes_per_token.f16 * pool.page_tokens - pool.bytes_per_page)
                * pool.backed_pages / 2 ** 20, 2) + " MiB"] as [string, string],
            ] : []),
            ["Reusable pages", fmt(pool.backed_pages - mapped)],
            ["Peak allocation", fmt(pool.peak_pages) + " pages"],
            ["Shared target steps", fmt(pool.shared_steps)],
            ...(s.native?.dflash && pool.draft_batches !== undefined ? [
              ["DFlash requests", s.native.batch_drafts ? "Batched" : "Separate"],
              ["DFlash batches", fmt(pool.draft_batches)],
              ["Draft calls batched", fmt(pool.batched_drafts)],
              ["Draft readbacks saved", fmt((pool.batched_drafts ?? 0) - pool.draft_batches)],
            ] as [string, string][] : []),
            ...(s.native?.active_draft_head ? [
              ["Draft scoring", s.native.active_draft_head === "separate" ? "Separate heads" : "Paired when possible"],
              ["Candidate selection", s.native.active_draft_head === "gpu" ? "GPU" : s.native.draft_head === "gpu" ? "CPU fallback" : "CPU"],
              ["Vocabulary pairs", fmt(pool.draft_head_pairs)],
              ["Draft readback", fmt((pool.draft_readback_bytes ?? 0) / 1024, 2) + " KiB"],
            ] as [string, string][] : []),
            ...(pool.target_rows ? [
              [adaptive ? "Latest row limit" : "Row limit per step", fmt(pool.target_rows)],
              ["Peak rows used", fmt(pool.peak_rows)],
              ["Steps over 8 rows", fmt(pool.wide_steps)],
            ] as [string, string][] : []),
          ]} />
        </section>
      )}
      {adaptive && (
        <section className="panel block-panel">
          <div className="line">
            <h3><Layers3 size={16} /> Adaptive verification</h3>
            <span className="pill">{s.upstream.busy_slots ? adaptive.phase : "idle"}</span>
          </div>
          <h4>Last decode step</h4>
          <Stats items={[
            ["Ready chats", fmt(adaptive.ready)],
            ["Selected / available rows", fmt(pool?.target_rows) + " / " + fmt(pool?.target_capacity)],
            ["Trials since load", fmt(adaptive.probes)],
            ["Trials kept", fmt(adaptive.promotions)],
            ["Returns to 8 rows", fmt(adaptive.fallbacks)],
            ...(adaptive.transfer_stops != null ? [
              ["Trials ended early for transfer cost", fmt(adaptive.transfer_stops)] as [string, string],
            ] : []),
          ]} />
          {trial && <>
            <h4>Last trial · {trial.ready} chats</h4>
            <Stats items={[
              ["Decision", trial.kept ? "Keep 16 rows" : "Use 8 rows"],
              ["Draft acceptance", trial.acceptance == null ? "—" : fmt(100 * trial.acceptance, 1) + "%"],
              ["8-row cost", cost(trial.baseline_ms_per_token)],
              ["16-row cost", cost(trial.wide_ms_per_token)],
              ...(trial.baseline_bytes_per_token != null && trial.wide_bytes_per_token != null ? [
                ["8-row expert traffic", fmt(trial.baseline_bytes_per_token / 2 ** 20, 2) + " MiB/token"],
                ["16-row expert traffic", fmt(trial.wide_bytes_per_token / 2 ** 20, 2) + " MiB/token"],
              ] as [string, string][] : []),
            ]} />
          </>}
        </section>
      )}
      {s.upstream.slots.map((slot) => {
        const r = rows(s).find((r) => r.slot === slot.id);
        const used = slot.busy
          ? slot.processed + slot.cached + slot.decoded
          : slot.tokens;
        return (
          <section key={slot.id} className="panel block-panel">
            <div className="line">
              <h3>
                <Layers3 size={16} />
                Slot {slot.id}
              </h3>
              <span className="pill">{slot.busy ? "Busy" : "Idle"}</span>
            </div>
            <h4>{pool ? "Mapped share of pool" : "Context"}</h4>
            <Meter current={pool ? pool.mapped_pages[slot.id] : used}
              total={pool ? pool.capacity_pages : slot.ctx} />
            <Stats
              items={[
                ...(pool ? [
                  ["Mapped / reserved pages", fmt(pool.mapped_pages[slot.id]) + " / " + fmt(pool.reserved_pages[slot.id])],
                  [slot.busy ? "Request tokens" : "Last request tokens", fmt(used)],
                ] as [string, string][] : [["Tokens", fmt(used) + " / " + fmt(slot.ctx)] as [string, string]]),
                ["Task", slot.task >= 0 ? "#" + slot.task : "—"],
                ["Prompt read", fmt(slot.busy ? slot.processed : r?.prompt)],
                ["Generated", fmt(slot.busy ? slot.decoded : r?.output)],
                ["Last decode", fmt(r?.decode) + " tok/s"],
                ["Speculative decoding", slot.speculative ? "On" : "Off"],
              ]}
            />
          </section>
        );
      })}
      {!s.upstream.slots.length && (
        <p className="empty panel">No slots reported by the model server</p>
      )}
    </div>
  );
}
function Meter({ current, total }: { current: number; total: number }) {
  return (
    <div className="meter">
      <i
        style={{
          width:
            (!total || current == null
              ? 0
              : Math.min((current / total) * 100, 100)) + "%",
        }}
      />
    </div>
  );
}

export function Hardware({ s }: { s: State }) {
  const h = s.hardware;
  if (!h)
    return <p className="empty panel">Waiting for Windows hardware counters</p>;
  function plot(
    name: string,
    field: keyof Point,
    value: number,
    unit: string,
    divisor = 1,
  ) {
    return (
      <div className="mini">
        <div className="line">
          <h4>{name}</h4>
          <b>
            {fmt(value == null ? null : value / divisor)} {unit}
          </b>
        </div>
        <Spark
          values={s.series.map((p) =>
            p[field] == null ? NaN : p[field] / divisor,
          )}
          labels={s.series.map((p) => time(p.time))}
          unit={unit}
          ceiling={unit === "%" ? 100 : 0}
        />
      </div>
    );
  }
  return (
    <div className="hardware">
      <section className="panel block-panel">
        <div className="line">
          <h3>
            <Gauge size={17} />
            {h.gpu}
          </h3>
          <small>Driver {h.driver}</small>
        </div>
        <div className="mini-cols">
          {plot("GPU load", "gpu", h.gpu_load, "%")}
          {plot("Power", "watts", h.power, "W")}
          {plot("Temperature", "temp", h.temperature, "°C")}
          {plot("VRAM", "vram", h.vram, "GiB", 2 ** 30)}
        </div>
        <div className="line">
          <h4>Dedicated memory</h4>
          <b>
            {gi(h.vram)} / {gi(h.vram_total)}
          </b>
        </div>
        <Meter current={h.vram} total={h.vram_total} />
        <Stats
          items={[
            ["Shared GPU memory", gi(h.shared)],
            ["Hotspot", fmt(h.hotspot) + " °C"],
            ["GPU clock", fmt(h.core_clock) + " MHz"],
            ["Memory clock", fmt(h.memory_clock) + " MHz"],
          ]}
        />
      </section>
      <section className="panel block-panel">
        <h3>
          <Cpu size={16} />
          {h.cpu}
        </h3>
        {plot("CPU load", "cpu", h.cpu_load, "%")}
        <div className="line">
          <h4>System memory</h4>
          <b>
            {gi(h.ram_total - h.ram_free)} / {gi(h.ram_total)}
          </b>
        </div>
        <Meter current={h.ram_total - h.ram_free} total={h.ram_total} />
        <hr />
        <h3>
          <HardDrive size={16} />
          Storage
        </h3>
        {plot("Disk reads", "disk", h.disk_read, "MiB/s", 2 ** 20)}
        <Stats
          items={[["Disk writes", fmt(h.disk_write / 2 ** 20) + " MiB/s"]]}
        />
      </section>
    </div>
  );
}

export function Logs({ logs }: { logs: string[] }) {
  const [warn, setWarn] = useState(false),
    [q, setQ] = useState(""),
    [follow, setFollow] = useState(true);
  const log = useRef<HTMLDivElement>(null);
  const warning = (l: string) => /\s[WE]\s|warn|error|fail/i.test(l);
  const items = logs.filter(
    (l) => (!warn || warning(l)) && l.toLowerCase().includes(q.toLowerCase()),
  );
  useEffect(() => {
    if (follow && log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [logs, follow, warn, q]);
  return (
    <section className="panel">
      <div className="block-head log-actions">
        <h3>
          <Terminal size={16} />
          Server logs
        </h3>
        <div className="search">
          <Search />
          <Input
            placeholder="Filter lines"
            aria-label="Filter lines"
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
        </div>
        <Button
          variant={warn ? "secondary" : "outline"}
          size="sm"
          aria-pressed={warn}
          onClick={() => setWarn(!warn)}
        >
          <TriangleAlert />
          Warnings only
        </Button>
        <Button variant="outline" size="sm" onClick={() => setFollow(!follow)}>
          {follow ? <Check /> : <ArrowDown />}
          {follow ? "Following" : "Jump to latest"}
        </Button>
      </div>
      <div
        className="log"
        ref={log}
        onScroll={(e) => {
          const t = e.currentTarget;
          if (t.scrollHeight - t.clientHeight - t.scrollTop > 35)
            setFollow(false);
        }}
      >
        {items.map((l, i) => (
          <div key={i} className={warning(l) ? "amber" : ""}>
            {l}
          </div>
        ))}
        {!items.length && <p className="empty">No matching log entries</p>}
      </div>
    </section>
  );
}

export function Expert({ s, run }: { s: State; run: () => void }) {
  const tests = s.history.filter((r) => r.mode === "expert");
  const r = s.active?.mode === "expert" ? s.active : tests[0];
  return (
    <section className="panel block-panel">
      <div className="line">
        <h3>
          <Cpu size={16} />
          Qwen4 · Layer 0 / expert 0{" "}
          <Hint text="Burn + CubeCL on Vulkan, using real Qwen4 weights with synthetic activations and an FP64 reference on the same INT4 weights." />
        </h3>
        <Button
          size="sm"
          disabled={!s.expert_available || !!s.active}
          onClick={run}
        >
          <Play />
          Test expert
        </Button>
      </div>
      <p className="subtle">
        {s.expert_available
          ? "Burn + CubeCL · INT4 · " + (r?.samples[0]?.adapter || "Vulkan")
          : "Fetch the expert weights with tools/fetch_qwen_expert.py"}
      </p>
      {r?.error && <p className="amber">{r.error}</p>}
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {[
                "Started",
                "Batch",
                "Median",
                "p95",
                "Max absolute error",
                "Packed size",
                "Samples",
              ].map((t) => (
                <th key={t}>{t}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {(s.active?.mode === "expert"
              ? [s.active, ...tests]
              : tests
            ).flatMap((t) =>
              t.samples.map((x) => (
                <tr key={t.id + "-" + x.batch}>
                  <td>{time(t.started)}</td>
                  <td>{x.batch}</td>
                  <td>{fmt(x.median_ms, 4)} ms</td>
                  <td>{fmt(x.p95_ms, 4)} ms</td>
                  <td>{x.max_abs_error.toExponential(3)}</td>
                  <td>{fmt(x.packed_bytes / 2 ** 20, 3)} MiB</td>
                  <td>{x.samples}</td>
                </tr>
              )),
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
