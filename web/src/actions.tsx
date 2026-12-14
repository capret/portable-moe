import { useEffect, useRef, useState } from "react";
import { Download, Clipboard, Play, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from "@/components/ui/dialog";
import { best, fmt, kvLabels, type KvCache, rows, start, post, type State, type Run } from "./lib/api";
import { Stats } from "./panels";

export type Action = "share" | "bench" | "pricing" | "model";
const fixtures = [
  [
    "Conversation",
    "Describe how a city could introduce a shared bike program. Give two examples of how to measure success.",
  ],
  [
    "Structured",
    "Return only a JSON array containing 20 items, each with integer fields for id, square and cube, starting with id 1.",
  ],
  [
    "Prose",
    "Write a short story about a lighthouse keeper discovering a message in a bottle.",
  ],
  [
    "Prefill",
    Array.from(
      { length: 90 },
      (_, i) => "Record " + i + " lists " + i * 7 + " units in stock.",
    ).join("\n") + "\nHow many units are in record 62? Reply with the number.",
  ],
];

function Bench({ s, fail }: { s: State; fail: (message: string) => void }) {
  const [results, setResults] = useState<Run[]>(() => {
    const previous = s.history
      .filter(
        (r) =>
          r.started >= (s.engine.started || 0) &&
          !r.cancelled &&
          !r.error &&
          r.timings,
      )
      .reverse();
    for (let i = previous.length - fixtures.length; i >= 0; i--) {
      if (
        fixtures.every(
          (fixture, index) => previous[i + index].prompt === fixture[1],
        )
      ) {
        return previous.slice(i, i + fixtures.length);
      }
    }
    return [];
  });
  const [busy, setBusy] = useState(false);
  const [task, setTask] = useState<number>();
  const cancelled = useRef(false);
  const inFlight = useRef(false);
  async function next(i: number) {
    if (cancelled.current || i >= fixtures.length) {
      setBusy(false);
      return;
    }
    if (inFlight.current) return;
    inFlight.current = true;
    try {
      const id = await start({
        mode: "model",
        prompt: fixtures[i][1],
        max_tokens: [128, 256, 128, 16][i],
        temperature: s.native ? 0 : [0.6, 0, 0.6, 0][i],
      });
      setTask(id);
      if (cancelled.current) await post("cancel", { id });
    } catch (e) {
      setBusy(false);
      fail(String(e));
    } finally {
      inFlight.current = false;
    }
  }
  function stop() {
    cancelled.current = true;
    if (task) post("cancel", { id: task }).catch((e) => fail(e.message));
  }
  function saveReport() {
    const report = results.map((run, i) => ({
      workload: fixtures[i][0],
      model: run.model,
      started: run.started,
      timings: run.timings,
      ...(run.native && {
        hits: run.native.hits,
        misses: run.native.misses,
        uploaded_bytes: run.native.uploaded_bytes,
      }),
    }));
    const file = new Blob([JSON.stringify(report, null, 2)], {
      type: "application/json",
    });
    const link = document.createElement("a");
    link.download = "portable-moe-benchmark.json";
    link.href = URL.createObjectURL(file);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  useEffect(() => {
    if (!task) return;
    const run = s.history.find((r) => r.id === task);
    if (!run) return;
    const list = results.concat(run);
    setResults(list);
    setTask(undefined);
    if (run.error || run.cancelled) {
      setBusy(false);
      if (run.error) fail(run.error);
      return;
    }
    next(list.length);
  }, [s]);
  useEffect(
    () => () => {
      cancelled.current = true;
    },
    [],
  );
  return (
    <>
      <p className="subtle">
        Four uncached local prompts sized for a 4,096-token context. Closing
        this panel ends the sequence after the active request.
      </p>
      <table>
        <thead>
          <tr>
            <th>Test</th>
            <th>Input</th>
            <th>Output</th>
            <th>Prefill</th>
            <th>Decode</th>
          </tr>
        </thead>
        <tbody>
          {fixtures.map(([name], i) => {
            const t = results[i]?.timings;
            return (
              <tr key={name}>
                <td>
                  {name}
                  {busy && i === results.length ? " …" : ""}
                </td>
                <td>{fmt(t?.prompt_n)}</td>
                <td>{fmt(t?.predicted_n)}</td>
                <td>{fmt(t?.prompt_per_second)}</td>
                <td>{fmt(t?.predicted_per_second)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="line">
        <small>Rates in tokens per second</small>
        {!busy &&
          results.length === fixtures.length &&
          !results.some((r) => r.error || r.cancelled) && (
            <Button variant="outline" onClick={saveReport}>
              <Download />
              Save JSON
            </Button>
          )}
        {busy ? (
          <Button variant="outline" onClick={stop}>
            <Square />
            Stop
          </Button>
        ) : (
          <Button
            disabled={!!s.active || !s.upstream.model}
            onClick={() => {
              setBusy(true);
              setResults([]);
              cancelled.current = false;
              next(0);
            }}
          >
            <Play />
            Run benchmark
          </Button>
        )}
      </div>
    </>
  );
}

function Share({ s, fail }: { s: State; fail: (message: string) => void }) {
  const [copied, set] = useState(false);
  const ref = useRef<HTMLCanvasElement>(null);
  const data = rows(s);
  useEffect(() => {
    const canvas = ref.current!;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#121617";
    ctx.fillRect(0, 0, 1200, 590);
    ctx.font = "bold 28px sans-serif";
    ctx.fillStyle = "#c7fa87";
    ctx.fillText("Portable MoE", 70, 80);
    ctx.fillStyle = "#eaf0f0";
    ctx.font = "600 52px sans-serif";
    ctx.fillText(s.upstream.model || "Local session", 70, 180, 1040);
    ctx.fillStyle = "#a3adb0";
    ctx.font = "28px sans-serif";
    ctx.fillText(
      [
        s.hardware?.gpu,
        s.upstream.meta?.ftype,
        s.native ? "Rust / wgpu" : "llama.cpp",
      ]
        .filter(Boolean)
        .join("    /    "),
      70,
      235,
      1050,
    );
    for (const [i, key] of (["decode", "prefill"] as const).entries()) {
      ctx.fillStyle = i ? "#b7a3ff" : "#c7fa87";
      ctx.font = "bold 84px monospace";
      ctx.fillText(fmt(best(data, key), 2), 70 + i * 545, 390, 490);
      ctx.fillStyle = "#ddd";
      ctx.font = "26px sans-serif";
      ctx.fillText("Peak " + key + " · tokens/s", 70 + i * 545, 445);
    }
    ctx.fillStyle = "#a3adb0";
    ctx.font = "23px sans-serif";
    ctx.fillText(
      data.length +
        (data.length === 1 ? " recent request" : " recent requests") +
        "    /    " +
        fmt(s.upstream.slot_count) +
        (s.upstream.slot_count === 1 ? " slot" : " slots") +
        "    /    " +
        new Date().toLocaleDateString(),
      70,
      535,
    );
  }, [s]);
  return (
    <>
      <canvas className="share-card" width={1200} height={590} ref={ref} />
      <div className="actions">
        <Button
          variant="outline"
          onClick={() =>
            ref.current!.toBlob(async (b) => {
              if (!b) return;
              try {
                await navigator.clipboard.write([
                  new ClipboardItem({ "image/png": b }),
                ]);
                set(true);
              } catch {
                fail(
                  "The browser blocked clipboard access. Save the PNG locally.",
                );
              }
            })
          }
        >
          <Clipboard />
          {copied ? "Copied" : "Copy image"}
        </Button>
        <Button
          onClick={() => {
            const a = document.createElement("a");
            a.href = ref.current!.toDataURL();
            a.download = "portable-moe.png";
            a.click();
          }}
        >
          <Download />
          Save PNG
        </Button>
      </div>
    </>
  );
}

function Pricing({ s }: { s: State }) {
  const [prices, set] = useState(() => [
    localStorage.getItem("inputPrice") || "0",
    localStorage.getItem("outputPrice") || "0",
  ]);
  const u = s.upstream;
  const cost =
    (u.prompt_total * Number(prices[0]) +
      u.generated_total * Number(prices[1])) /
    1e6;
  return (
    <>
      <div className="settings">
        {["Input", "Output"].map((key, i) => (
          <label key={key}>
            {key} USD / million tokens
            <Input
              type="number"
              step="0.01"
              min="0"
              value={prices[i]}
              onChange={(e) => {
                const next = [...prices];
                next[i] = e.target.value;
                set(next);
                localStorage.setItem(key.toLowerCase() + "Price", next[i]);
              }}
            />
          </label>
        ))}
      </div>
      <Stats
        items={[
          ["Processed prompt tokens", fmt(u.prompt_total)],
          ["Generated tokens", fmt(u.generated_total)],
          [
            "Estimated equivalent cost",
            cost >= 0 ? "$" + cost.toFixed(6) : "—",
          ],
        ]}
      />
    </>
  );
}

function ModelActions({ s, close, fail }: {
  s: State;
  close: () => void;
  fail: (message: string) => void;
}) {
  const loading = !s.engine.wanted;
  const configure = loading && s.native && "context_plan" in s.native;
  const checkpoints = s.native?.checkpoints ?? [];
  const [checkpoint, setCheckpoint] = useState(s.native?.checkpoint ?? checkpoints[0]?.name);
  const selected = checkpoints.find(c => c.name === checkpoint);
  const [auto, setAuto] = useState(s.native?.context_length === null);
  const [tokens, setTokens] = useState(String(s.native?.context_length ?? 8192));
  const [concurrency, setConcurrency] = useState(
    s.native?.automatic_running ? "auto" : String(s.native?.max_running || 1),
  );
  const canSetConcurrency = configure && s.native?.automatic_running !== undefined;
  const kvSizes = configure ? s.native?.kv_bytes_per_token : undefined;
  const canOffload = configure && s.native?.kv_host_mib !== undefined;
  const [hostMiB, setHostMiB] = useState(String(s.native?.kv_host_mib ?? 0));
  const [layout, setLayout] = useState<string>(s.native?.cache_layout ?? "uniform");
  const requested = s.native?.requested_slots;
  const canBudget = configure && requested !== undefined;
  const [sizing, setSizing] = useState<string>(typeof requested === "string" ? requested : "fixed");
  const [slotCount, setSlotCount] = useState(String(typeof requested === "number" ? requested : (s.native?.slots ?? 64)));
  const [expertMiB, setExpertMiB] = useState(String(s.native?.expert_host_mib ?? ""));
  const [reserveMiB, setReserveMiB] = useState(String(s.native?.reserve_mib ?? ""));
  const [overlap, setOverlap] = useState(s.native?.overlap_transfers ?? false);
  const canSetLayout = configure && s.native?.overlap_transfers !== undefined && (canBudget || s.native.slots >= 64 || s.native.cache_layout !== "uniform");
  const canOverlap = configure && s.native?.overlap_transfers !== undefined && s.native.expert_kernel === "matrix" &&
    (s.native.gpu_route_layers ?? 0) > 0 && s.native.prefill_routing !== "cpu";
  const [sharePrefixes, setSharePrefixes] = useState(s.native?.share_prefixes ?? false);
  const canShare = canSetConcurrency && concurrency !== "1" && s.native?.share_prefixes !== undefined;
  const [elasticExperts, setElasticExperts] = useState(s.native?.elastic_experts ?? false);
  const canBalance = canSetConcurrency && concurrency !== "1" && s.native?.elastic_experts !== undefined;
  const [kvMigration, setKvMigration] = useState(s.native?.kv_migration ?? true);
  const canMigrate = canOffload && selected?.supports_kv_migration !== false && Number(hostMiB) > 0 && concurrency !== "1" && s.native?.kv_migration !== undefined;
  const [kv, setKv] = useState<KvCache>(s.native?.kv_cache ?? "f32");
  const [targetRows, setTargetRows] = useState<number | "auto">(s.native?.target_rows ?? 8);
  const maxTargetRows = Math.min(s.native?.max_target_rows ?? 16, concurrency === "auto" ? 32 : 8 * Number(concurrency));
  const canSetRows = canSetConcurrency && concurrency !== "1" && s.native?.target_rows !== undefined;
  const [batchDrafts, setBatchDrafts] = useState(s.native?.batch_drafts ?? true);
  const canBatchDrafts = canSetRows && s.native?.dflash && s.native.batch_drafts !== undefined;
  const [draftHead, setDraftHead] = useState<string>(s.native?.draft_head ?? "separate");
  const canSetHead = configure && s.native?.dflash && s.native.draft_head !== undefined;
  const [sending, setSending] = useState(false);
  return (
    <form onSubmit={(e) => {
      e.preventDefault();
      if (sending) return;
      setSending(true);
      post("model", {
        load: loading,
        ...(configure && selected ? { checkpoint: selected.name } : {}),
        ...(configure ? { context: auto ? "auto" : Number(tokens) } : {}),
        ...(canSetConcurrency ? { max_running: concurrency === "auto" ? "auto" : Number(concurrency) } : {}),
        ...(kvSizes ? { kv_cache: kv } : {}),
        ...(canOffload ? { kv_host_mib: Number(hostMiB) } : {}),
        ...(canBudget ? {
          expert_slots: sizing === "fixed" ? Number(slotCount) : sizing,
          vram_reserve_mib: sizing === "fixed" || reserveMiB === "" ? null : Number(reserveMiB),
          expert_host_mib: expertMiB === "" ? null : Number(expertMiB),
        } : {}),
        ...(canSetLayout ? { cache_layout: layout } : {}),
        ...(canOverlap ? { overlap_transfers: overlap } : {}),
        ...(canShare ? { share_prefixes: sharePrefixes } : {}),
        ...(canBalance ? { elastic_experts: elasticExperts } : {}),
        ...(canMigrate ? { kv_migration: kvMigration } : {}),
        ...(canSetRows ? { target_rows: targetRows === "auto" ? "auto" : Math.min(maxTargetRows, targetRows) } : {}),
        ...(canBatchDrafts ? { batch_drafts: batchDrafts } : {}),
        ...(canSetHead ? { draft_head: draftHead } : {}),
      }).then(close).catch((err) => {
        setSending(false);
        fail(err.message);
      });
    }}>
      {configure && (
        <div className="settings context-options">
          {selected && (
            <label className="checkpoint-choice">
              Model · Q2_K
              <select value={checkpoint} disabled={checkpoints.length === 1} onChange={e => setCheckpoint(e.target.value)}>
                {checkpoints.map(c => (
                  <option key={c.name} value={c.name}>
                    {c.name} · {(c.bytes / 2 ** 30).toFixed(1)} GiB
                  </option>
                ))}
              </select>
            </label>
          )}
          {canSetConcurrency && (
            <label>
              Concurrent requests
              <select value={concurrency} onChange={e => setConcurrency(e.target.value)}>
                <option value="auto">Auto · GPU memory</option>
                {[1, 2, 3, 4, 5, 6, 7, 8].map(n => (
                  <option value={n} key={n}>{n === 1 ? "1 · Sequential" : n}</option>
                ))}
              </select>
            </label>
          )}
          <label>
            {concurrency === "1" ? "Context per chat" : "Shared context"}
            <select value={auto ? "auto" : "fixed"} onChange={(e) => setAuto(e.target.value === "auto")}>
              <option value="auto">Automatic</option>
              <option value="fixed">Fixed size</option>
            </select>
          </label>
          {!auto && (
            <label>
              Total tokens
              <Input type="number" required min={64} step={1} value={tokens}
                onChange={(e) => setTokens(e.target.value)} />
            </label>
          )}
          {kvSizes && (
            <label>
              KV cache precision
              <select value={kv} onChange={e => setKv(e.target.value as KvCache)}>
                {(Object.keys(kvLabels) as KvCache[]).filter(mode => kvSizes[mode] != null).map(mode => (
                  <option key={mode} value={mode}>
                    {kvLabels[mode]} · {fmt(kvSizes[mode] / 1024, 3)} KiB/token
                  </option>
                ))}
              </select>
            </label>
          )}
          {canOffload && (
            <label>
              Host KV budget (MiB)
              <Input type="number" min={0} max={4294967295} required step={1} value={hostMiB}
                onChange={e => setHostMiB(e.target.value)} />
            </label>
          )}
          {canBudget && <>
            <label>
              Expert VRAM budget
              <select value={sizing} onChange={e => setSizing(e.target.value)}>
                <option value="fixed">Fixed slots</option>
                <option value="auto">Automatic at load</option>
                <option value="adaptive">Adaptive between requests</option>
              </select>
            </label>
            {sizing === "fixed" ? <label>
              Average slots per layer
              <Input required type="number" min={layout === "uniform" ? 8 : 64} max={256}
                value={slotCount} onChange={e => setSlotCount(e.target.value)} />
            </label> : <label>
              VRAM reserve (MiB)
              <Input type="number" min={512} max={4294967295}
                placeholder={sizing === "auto" ? "1024" : "Scale with GPU memory"}
                value={reserveMiB} onChange={e => setReserveMiB(e.target.value)} />
            </label>}
            <label>
              Expert RAM limit (MiB)
              <Input type="number" min={0} max={4294967295} placeholder="All requested banks"
                value={expertMiB} onChange={e => setExpertMiB(e.target.value)} />
            </label>
          </>}
          {canSetLayout && (
            <label>
              Expert storage
              <select value={layout} onChange={e => setLayout(e.target.value)}>
                <option value="uniform">Uniform · Equal slots per layer</option>
                <option value="profiled">Profiled · Favor busy layers</option>
                <option value="resident">Resident · Keep whole layers on GPU</option>
                {s.native?.supports_tiered && <option value="tiered">Tiered · Fit GPU routing to RAM limit</option>}
              </select>
            </label>
          )}
          {canOverlap && (
            <label>
              Prompt weight transfers
              <select value={overlap ? "overlap" : "serial"} onChange={e => setOverlap(e.target.value === "overlap")}>
                <option value="serial">Separate transfers</option>
                <option value="overlap">Overlap with scalar gate calculations</option>
              </select>
            </label>
          )}
          {canShare && (
            <label>
              Prefix reuse
              <select value={sharePrefixes ? "shared" : "private"} onChange={e => setSharePrefixes(e.target.value === "shared")}>
                <option value="private">Same chat only</option>
                <option value="shared">Across trusted chats</option>
              </select>
            </label>
          )}
          {canBalance && (
            <label>
              Expert cache
              <select value={elasticExperts ? "elastic" : "fixed"} onChange={e => setElasticExperts(e.target.value === "elastic")}>
                <option value="fixed">Keep initial size</option>
                <option value="elastic">Borrow unused KV memory</option>
              </select>
            </label>
          )}
          {canMigrate && (
            <label>
              KV page migration
              <select value={kvMigration ? "auto" : "off"} onChange={e => setKvMigration(e.target.value === "auto")}>
                <option value="auto">Auto · Favor frequently read pages</option>
                <option value="off">Off · Fixed placement</option>
              </select>
            </label>
          )}
          {canSetRows && (
            <label>
              Target rows per step
              <select value={targetRows === "auto" ? "auto" : Math.min(maxTargetRows, targetRows)} onChange={e =>
                setTargetRows(e.target.value === "auto" ? "auto" : Number(e.target.value))}>
                {s.native?.supports_auto_rows && <option value="auto">Auto · 8 or 16</option>}
                {Array.from({length: maxTargetRows - 7}, (_, i) => i + 8).map(n => (
                  <option key={n} value={n}>{n === 8 ? "8 · Standard" : n === 16 ? "16 · Wide" : n}</option>
                ))}
              </select>
            </label>
          )}
          {canBatchDrafts && (
            <label>
              DFlash requests
              <select value={batchDrafts ? "shared" : "separate"} onChange={e => setBatchDrafts(e.target.value === "shared")}>
                <option value="shared">Batch ready chats</option>
                <option value="separate">Draft separately</option>
              </select>
            </label>
          )}
          {canSetHead && (
            <label>
              DFlash scoring
              <select value={draftHead} onChange={e => setDraftHead(e.target.value)}>
                <option value="separate">Separate heads · CPU selection</option>
                <option value="paired">Paired heads · CPU selection</option>
                <option value="gpu">Paired heads · GPU selection</option>
              </select>
            </label>
          )}
          {kvSizes && <p>
            Per-token sizes include the sparse index.
            {(kv === "int8" || kv === "int4") && <> {kvLabels[kv]} uses {fmt(100 * (1 - kvSizes[kv] / kvSizes.f16), 1)}% less page memory than FP16 and can change answers.
              {kv === "int4" && " INT4 is experimental. Check answer quality before relying on it."}
              {s.native?.dflash && " DFlash stays in FP16."}</>}
          </p>}
          {canOffload && <p>
            {Number(hostMiB) > 0
              ? (auto
                  ? "Host memory can extend the automatic context."
                  : "Host memory replaces part of the fixed context, leaving at least one page on the GPU.") +
                (concurrency === "1" ? " The two chats split this budget." : " Overflow pages allocate on demand.") +
                " Host access can slow generation."
              : "Set a host budget above zero to allow KV pages in host memory."}
          </p>}
          {canShare && sharePrefixes && <p>
            Copies a matching completed prefix from another cached chat. Use only with trusted chats.
            Timing and reuse counts can reveal that a prompt was seen before.
          </p>}
          {canBalance && elasticExperts && <p>
            Experts can borrow GPU space reserved for context. Larger chats reclaim it before processing.
            Resizing can delay the first token.
          </p>}
          {canMigrate && kvMigration && <p>
            With multiple slots, Auto moves frequently read KV pages to the GPU. Copies can slow short replies.
          </p>}
          {canSetHead && draftHead !== "separate" && <p>
            {canBatchDrafts && batchDrafts ? "Two ready chats can share vocabulary scoring." : "Scoring runs one chat at a time with these settings."}
            {draftHead === "gpu" && " GPU selection uses about 243 MiB extra VRAM and falls back to CPU selection if needed."}
          </p>}
          <p>{auto
            ? "Uses the model limit and available GPU memory. If memory data is unavailable, sizing starts at 8,192 tokens or less."
            : "Includes the chat template, message history and space for the reply. Larger contexts leave less memory for experts."}</p>
          {concurrency === "auto" && <p>Auto fits up to eight requests after sizing the context. Without GPU memory data it uses one slot.</p>}
          {canSetRows && <p>{targetRows === "auto"
            ? "Auto starts with 8 rows and tests 16 when draft tokens are available. It tracks acceptance, time and expert transfers per token. View the last decision in Slots."
            : "Each generating chat uses one row. Extra rows can check draft tokens together. Wider steps may take longer. The device and number of slots limit the active width."}</p>}
          {concurrency !== "1" && <p>Requests share this context in 64-token pages. Each prompt and reply must fit before a request starts.</p>}
        </div>
      )}
      <div className="actions">
        <Button type="button" variant="outline" onClick={close}>Cancel</Button>
        <Button type="submit" disabled={sending || (!!configure && s.engine.running)}>
          {loading ? "Load model" : "Unload model"}
        </Button>
      </div>
    </form>
  );
}

export function Actions({
  s,
  action,
  close,
  fail,
}: {
  s: State;
  action: Action | null;
  close: () => void;
  fail: (message: string) => void;
}) {
  const content = {
    share: [
      "Share performance",
      "Create a local image of peak request rates. Prompts and responses are excluded.",
    ],
    bench: [
      "Run a benchmark",
      "Measure prefill and decode across four workloads.",
    ],
    pricing: [
      "Token pricing",
      "Estimate what the current server totals would cost at your rates.",
    ],
    model: [
      s.engine.wanted ? "Unload model" : "Load model",
      s.engine.wanted
        ? s.native
          ? "Release the native GPU weights and expert cache. Loading again starts new counters."
          : "Stop the managed local server and release its model memory. Reloading starts new server counters."
        : s.native
          ? "Choose a local GGUF checkpoint and configure the Rust wgpu engine."
          : "Start Qwen4-35B-A3B Q2_K on Vulkan0 with one slot and a 4,096-token context.",
    ],
  };
  if (!action) return null;
  return (
    <Dialog
      open
      onOpenChange={(v) => {
        if (!v) close();
      }}
    >
      <DialogContent className="modal">
        <DialogTitle>{content[action][0]}</DialogTitle>
        <DialogDescription>{content[action][1]}</DialogDescription>
        {action === "bench" && <Bench s={s} fail={fail} />}
        {action === "share" && <Share s={s} fail={fail} />}
        {action === "pricing" && <Pricing s={s} />}
        {action === "model" && <ModelActions s={s} close={close} fail={fail} />}
      </DialogContent>
    </Dialog>
  );
}
