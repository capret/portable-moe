import { RequestProfile } from "./profile";
import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import {
  ArrowUp,
  Search,
  Clipboard,
  Check,
  Trash2,
  Square,
  Plus,
  SlidersHorizontal,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  duration,
  draftVocabLabels,
  kvLabels,
  fmt,
  gi,
  inFlight,
  prefillLabels,
  status,
  time,
  start,
  post,
  type State,
  type DraftVocab,
  type VerifyWindow,
  type AutoDraftStats,
  type Message,
  type Run,
} from "./lib/api";

function switches({ fallbacks, retries }: AutoDraftStats) {
  return `${fallbacks} ${fallbacks === 1 ? "fallback" : "fallbacks"} · ${retries} ${retries === 1 ? "retry" : "retries"}`;
}

function AutoSummary({ stats }: { stats: AutoDraftStats }) {
  return (
    <div className="meta">
      Auto · {fmt(stats.greedy_steps)} greedy {stats.greedy_steps === 1 ? "step" : "steps"}
      {" "}· {fmt(stats.draft_batches)} draft {stats.draft_batches === 1 ? "batch" : "batches"}
      {" "}· {switches(stats)}
      {stats.draft_ms_per_token != null && (
        <div>
          Recent cost per token · Greedy {fmt(stats.greedy_ms_per_token)} ms
          {" "}· DFlash 2 with verification {fmt(stats.draft_ms_per_token)} ms
        </div>
      )}
    </div>
  );
}

function Copy({ value }: { value: string }) {
  const [label, set] = useState("Copy");
  return (
    <Button
      variant="ghost"
      size="sm"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(value);
          set("Copied");
        } catch {
          set("Copy failed");
        }
        setTimeout(() => set("Copy"), 1800);
      }}
    >
      {label === "Copied" ? <Check /> : <Clipboard />}
      {label}
    </Button>
  );
}
function Transcript({ messages }: { messages: Message[] }) {
  return (
    <>
      {messages.map((m, i) => (
        <article className={"message " + m.role} key={i}>
          <div className="line">
            <h4>
              {m.role === "user"
                ? "You"
                : m.role === "assistant"
                  ? "Assistant"
                  : "System"}
            </h4>
            <Copy value={m.content} />
          </div>
          {m.role === "user" ? (
            <p className="user-text">{m.content}</p>
          ) : (
            <Markdown skipHtml components={{ img: () => null }}>
              {m.content}
            </Markdown>
          )}
        </article>
      ))}
    </>
  );
}

function detail(r: Run, tab: string) {
  if (tab === "profile" && r.native?.profile)
    return JSON.stringify(r.native.profile, null, 2);
  if (tab === "input") return JSON.stringify(r.input, null, 2);
  if (tab === "result")
    return JSON.stringify(
      {
        output: r.output,
        timings: r.timings,
        samples: r.samples,
        native: r.native ?? undefined,
        error: r.error,
        cancelled: r.cancelled,
      },
      null,
      2,
    );
  return r.output || r.error || JSON.stringify(r.samples, null, 2);
}
export function Inspector({
  s,
  fail,
}: {
  s: State;
  fail: (msg: string) => void;
}) {
  const [query, setQuery] = useState(""),
    [filter, setFilter] = useState("All"),
    [tab, setTab] = useState("read"),
    [id, setId] = useState<number>();
  const [confirm, setConfirm] = useState(false);
  const list = [...inFlight(s), ...s.history];
  const visible = list.filter(
    (r) =>
      (filter === "All" || status(r) === filter) &&
      [r.model, r.output, r.prompt, r.error, r.id]
        .join(" ")
        .toLowerCase()
        .includes(query.toLowerCase()),
  );
  const index = Math.max(
    visible.findIndex((r) => r.id === id),
    0,
  );
  const selected = visible[index];
  const view = tab === "profile" && !selected?.native?.profile ? "read" : tab;
  const body = selected ? detail(selected, view) : "";
  useEffect(() => {
    const keys = (e: KeyboardEvent) => {
      if (
        !selected ||
        e.ctrlKey ||
        e.metaKey ||
        e.altKey ||
        (e.target as HTMLElement).matches("input, textarea")
      )
        return;
      if (e.key === "j" || e.key === "k")
        setId(
          visible[
            Math.max(
              0,
              Math.min(visible.length - 1, index + (e.key === "j" ? 1 : -1)),
            )
          ].id,
        );
      if (["1", "2", "3"].includes(e.key))
        setTab(["read", "input", "result"][Number(e.key) - 1]);
      if (e.key === "c")
        navigator.clipboard.writeText(body).catch(() => fail("Copy failed"));
    };
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  });
  return (
    <div className="inspector panel">
      <aside>
        <div className="search">
          <Search />
          <Input
            aria-label="Search requests"
            placeholder="Search prompts, responses or ID"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <div className="line">
          <div className="filters">
            {["All", "Active", ...(s.waiting?.length || filter === "Queued" ? ["Queued"] : []), "Error"].map((x) => (
              <button
                key={x}
                aria-pressed={filter === x}
                onClick={() => setFilter(x)}
              >
                {x} {list.filter((r) => x === "All" || status(r) === x).length}
              </button>
            ))}
          </div>
          <button
            className="icon-action"
            aria-label="Clear history"
            onClick={() => setConfirm(!confirm)}
          >
            <Trash2 size={15} />
          </button>
        </div>
        {confirm && (
          <div className="line">
            <span>Clear completed runs?</span>
            <Button
              size="sm"
              onClick={() =>
                post("clear", {})
                  .then(() => setConfirm(false))
                  .catch((e) => fail(e.message))
              }
            >
              Clear
            </Button>
          </div>
        )}
        <div className="request-list">
          {visible.map((r) => (
            <button
              className="request"
              key={r.id}
              aria-current={r === selected}
              onClick={() => setId(r.id)}
            >
              <span className="line">
                <span>
                  #{r.id} · {time(r.started)}
                </span>
                <span className={r.error ? "amber" : ""}>{status(r)}</span>
              </span>
              <b>{r.prompt || "Native expert test"}</b>
              <small>
                {duration(r.elapsed_ms)}{" "}
                {r.timings
                  ? " · " + fmt(r.timings.predicted_n) + " generated"
                  : ""}
              </small>
            </button>
          ))}
          {!visible.length && (
            <p className="empty">No matching console requests</p>
          )}
        </div>
        <small>J / K to move · 1–3 to switch views · C to copy</small>
      </aside>
      <section>
        {selected ? (
          <>
            <div className="line">
              <h3>
                #{selected.id} · {selected.model}
                {selected.slot != null && " · Slot " + selected.slot}
              </h3>
              {selected.mode === "model" && selected.elapsed_ms == null && !selected.cancelled && (
                <Button variant="outline" size="sm" onClick={() =>
                  post("cancel", { id: selected.id }).catch(e => fail(e.message))
                }><Square /> Stop</Button>
              )}
              <Copy value={body} />
            </div>
            {selected.input?.session_id && (
              <div className="meta break-all">
                Session {selected.input.session_id}
                {selected.native && ` · ${fmt(selected.native.cached)} cached tokens`}
                {selected.native?.cross_session_prefix && " · Copied from another chat"}
              </div>
            )}
            <Tabs value={view} onValueChange={setTab}>
              <TabsList>
                <TabsTrigger value="read">Transcript</TabsTrigger>
                <TabsTrigger value="input">Input</TabsTrigger>
                <TabsTrigger value="result">Result</TabsTrigger>
                {selected.native?.profile && (
                  <TabsTrigger value="profile">Profile</TabsTrigger>
                )}
              </TabsList>
            </Tabs>
            {selected.timings && (
              <div className="meta">
                {fmt(selected.timings.prompt_n)} processed ·{" "}
                {fmt(selected.timings.cache_n)} cached ·{" "}
                {fmt(selected.timings.predicted_n)} output ·{" "}
                {fmt(selected.timings.predicted_per_second, 2)} tok/s
              </div>
            )}
            {selected.native?.prefill_kernel && (
              <div className="meta">
                {prefillLabels[selected.native.prefill_kernel]} prefill
                {selected.native.prefill_kernel !== "standard" &&
                  ` · ${fmt(selected.native.tiled_prompt_tokens)} tokens in 32-row tiles`}
                {!!selected.native.delta_prompt_tokens &&
                  ` · DeltaNet grouped ${fmt(selected.native.delta_prompt_tokens)} tokens in batches of up to four`}
              </div>
            )}
            {selected.native?.expert_kernel === "matrix" && (
              <div className="meta">
                Expert matrices · {selected.native.expert_matrix_rows
                  ? `${fmt(selected.native.expert_matrix_rows)} assignments in ${fmt(selected.native.expert_matrix_tiles)} tiles`
                  : "No eligible prompt groups"}
                {!!selected.native.expert_matrix_pairs &&
                  ` · ${fmt(selected.native.expert_matrix_pairs)} tile pairs processed together`}
                {!!selected.native.interleaved_fills &&
                  ` · ${fmt(selected.native.interleaved_fills)} of ${fmt(selected.native.prefill_gpu_fills)} GPU fills loaded down weights during gate/up`}
              </div>
            )}
            {selected.native?.gpu_prompt_rows != null && (
              <div className="meta">
                Prompt routing · {fmt(selected.native.gpu_prompt_rows)} GPU-routed rows
                {" "}· {fmt(selected.native.prefill_route_readbacks)} prefill routing waits
                {" "}· {fmt((selected.native.prefill_readback_bytes ?? 0) / 1024, 1)} KiB read back
              </div>
            )}
            {selected.native && (selected.native.neural_draft || !!selected.native.state_commits) && (
              <div className="meta">
                {selected.native.neural_draft ? "DFlash 2" : "Prompt lookup"}
                {" "}· {fmt(selected.native.accepted)} / {fmt(selected.native.proposed)} accepted
                {selected.native.neural_draft && <> · {fmt(selected.native.draft_ms, 1)} ms {selected.native.batched_draft_calls ? "draft time share" : "drafting"}</>}
                {selected.native.state_commits == null
                  ? <> · {fmt(selected.native.state_repairs)} state repairs</>
                  : <> · {fmt(selected.native.state_commits)} state commits ({fmt(selected.native.state_repairs)} partial)</>}
              </div>
            )}
            {!!selected.native?.draft_calls && (
              <div className="meta">
                {draftVocabLabels[selected.native.draft_vocab ?? "full"]} draft vocabulary
                {" "}· {fmt(selected.native.draft_vocab_rows)} tokens per position in last call
                {" "}· {selected.native.draft_vocab === "guarded"
                  ? `${fmt(selected.native.draft_reduced_calls)} of ${fmt(selected.native.draft_calls)} calls reduced`
                  : `${fmt(selected.native.draft_calls)} ${selected.native.draft_calls === 1 ? "call" : "calls"}`}
                {selected.native.draft_ms != null &&
                  <> · {fmt(selected.native.draft_ms / selected.native.draft_calls, 2)} ms/call</>}
                {!!selected.native.batched_draft_calls &&
                  <> · {fmt(selected.native.batched_draft_calls)} batched · shared time split equally</>}
              </div>
            )}
            {selected.native?.neural_draft && selected.native.verify_window && (
              <div className="meta">
                {selected.native.verify_window === "adaptive" ? "Adaptive" : "Full"} verification
                {" "}· {fmt(selected.native.decode_rows)} target decode rows
                {" "}· {fmt(selected.native.trimmed_blocks)} blocks shortened
                {" "}· {fmt(selected.native.skipped_proposals)} proposals skipped
              </div>
            )}
            {!!selected.native?.shared_steps && (
              <div className="meta" title="Unused target rows go to the other slot. A saved proposal is checked again by the target before it can be accepted.">
                {fmt(selected.native.shared_steps)} shared passes
                {" "}· {fmt(selected.native.borrowed_rows ?? 0)} extra rows from the other slot
                {selected.native.neural_draft && (
                  <> · {fmt(selected.native.reused_draft_tokens ?? 0)} draft tokens reused
                    {" "}over {fmt(selected.native.reused_draft_steps ?? 0)} passes</>
                )}
              </div>
            )}
            {selected.native?.decode_windows?.some((count) => count > 0) && (
              <div className="meta">
                {selected.native.shared_steps ? "Target passes by rows for this request" : "Target passes by batch size"}
                {selected.native.short_windows && " · short-window kernels enabled"}
                {selected.native.decode_windows.map((count, i) => count > 0 && (
                  <span key={i}> · {i + 1} {i === 0 ? "row" : "rows"} × {fmt(count)}</span>
                ))}
              </div>
            )}
            {selected.native && (!!selected.native.fused_dispatches || !!selected.native.saved_compute_passes) && (
              <div className="meta">
                Decode scheduling
                {!!selected.native.fused_dispatches && <> · {fmt(selected.native.fused_dispatches)} dispatches removed by fusion</>}
                {!!selected.native.saved_compute_passes && <> · {fmt(selected.native.saved_compute_passes)} fewer compute passes</>}
              </div>
            )}
            {!!selected.native?.prepared_buffers && (
              <div className="meta" title="The CPU records a fresh command buffer while the GPU runs. Preparation time overlaps GPU execution.">
                Command recording · {fmt(selected.native.recorded_ahead)} of {fmt(selected.native.decode_windows?.reduce((sum, n) => sum + n, 0))} target steps ready in advance
                {" "}· {fmt(selected.native.prepared_buffers)} buffers prepared
                {" "}· {fmt(selected.native.prepare_ms, 2)} ms preparing buffers
              </div>
            )}
            {selected.native?.auto_draft && (
              <AutoSummary stats={selected.native.auto_draft} />
            )}
            {selected.native?.gpu_verify_batches != null && !!selected.native.proposed && (
              <div className="meta">
                GPU routing · {fmt(selected.native.gpu_verify_batches)} verification batches
                {" "}· {fmt(selected.native.gpu_verify_rows)} rows
                {" "}· {fmt(selected.native.decode_route_readbacks)} decode routing waits
              </div>
            )}
            {selected.native?.kv_cache && (
              <div className="meta">
                {kvLabels[selected.native.kv_cache]} KV cache
                {" "}· {fmt((selected.native.kv_bytes_per_session ?? 0) / 2 ** 20, 2)} MiB per chat
              </div>
            )}
            {selected.native?.cache_policy && (
              <div className="meta">
                {selected.native.cache_policy === "lru" ? "LRU" : "Adaptive"} cache
                {selected.native.cache_layout === "tiered" ? " · Tiered layout" : selected.native.cache_layout === "resident" ? " · Resident layout" : selected.native.cache_layout === "profiled" ? " · Profiled layout" : ""} ·{" "}
                {fmt(selected.native.decode_misses)} decode misses ·{" "}
                {gi(selected.native.decode_uploaded_bytes)} of weights transferred during decode
              </div>
            )}
            {!!selected.native?.cpu_expert_layers && (
              <div className="meta">
                Hybrid decode · {selected.native.cpu_expert_layers} layers ·{" "}
                {fmt(selected.native.cpu_experts)} CPU expert calls in{" "}
                {fmt(selected.native.cpu_expert_ms, 1)} ms ·{" "}
                {fmt((selected.native.cpu_result_bytes ?? 0) / 1024)} KiB returned to GPU
              </div>
            )}
            {view === "profile" && selected.native?.profile ? (
              <RequestProfile
                data={selected.native.profile}
                neuralDraft={selected.native.neural_draft}
              />
            ) : view === "read" && selected.mode === "model" ? (
              <>
                <Transcript
                  messages={[
                    ...(selected.input?.messages || []),
                    { role: "assistant", content: body || "Generating…" },
                  ]}
                />
                {selected.cancelled && <p>Stopped</p>}
              </>
            ) : (
              <pre>{body}</pre>
            )}
          </>
        ) : (
          <p className="empty">Select a console request to inspect it here.</p>
        )}
      </section>
    </div>
  );
}

type Conversation = {
  messages: Message[];
  pending?: number;
  started?: number;
  last?: { id: number; started: number };
};
const chatSlots = ["A", "B", "C", "D", "E", "F", "G", "H"] as const;
type ChatSlot = (typeof chatSlots)[number];
// Keep the existing browser transcript and unsent draft in Chat A.
function chatKey(key: string, slot: ChatSlot) {
  return slot === "A" ? key : key + "-" + slot.toLowerCase();
}
function restore(slot: ChatSlot): Conversation {
  try {
    return (
      JSON.parse(sessionStorage.getItem(chatKey("conversation", slot)) || "null") || {
        messages: [],
      }
    );
  } catch {
    return { messages: [] };
  }
}
export function Chat({ s, fail }: { s: State; fail: (msg: string) => void }) {
  const continuous = !!s.native?.pool || (s.native?.max_running ?? 1) > 1;
  // Conversation names stay accessible after reloading with fewer GPU slots.
  const capacity = s.native?.session_capacity ?? 0;
  const choices = chatSlots.filter((name, i) => i < capacity || (capacity > 0 && (
    sessionStorage.getItem(chatKey("conversation", name)) || sessionStorage.getItem(chatKey("draft", name))
  )));
  const multiple = choices.length > 1;
  const busy = !!s.active && (!continuous || s.active.mode === "expert");
  const [slot, setSlot] = useState<ChatSlot>(() =>
    choices.find(name => name === sessionStorage.getItem("chat-slot")) ?? "A",
  );
  const [chat, setChat] = useState<Conversation>(() => restore(slot));
  const [prompt, setPrompt] = useState(
    () => sessionStorage.getItem(chatKey("draft", slot)) || "",
  );
  const [settings, setSettings] = useState(false),
    [max, setMax] = useState(512),
    [temperature, setTemperature] = useState(0);
  const [profile, setProfile] = useState(false);
  const [adaptive, setAdaptive] = useState<boolean>();
  const [cpuLayers, setCpuLayers] = useState(0);
  const [matrices, setMatrices] = useState(true);
  const useAdaptive = adaptive ?? (s.native?.cache_policy === "adaptive");
  const [draft, setDraft] = useState<number | "auto">(0);
  const [vocab, setVocab] = useState<DraftVocab>();
  const [windowPolicy, setWindowPolicy] = useState<VerifyWindow>();
  const verifyWindow = s.native?.dflash && s.native.verify_window && draft !== 0
    ? windowPolicy ?? s.native.verify_window
    : undefined;
  const draftVocab = s.native?.dflash && s.native.draft_vocab && draft !== 0
    ? vocab ?? s.native.draft_vocab
    : undefined;
  const maxDraft = s.native?.supports_auto_draft
    ? 7
    : Math.min(7, Math.floor((s.native?.slots || 8) / 8) - 1);
  const context = s.native?.context_length ?? s.upstream.meta?.n_ctx ?? 8192;
  const maxOutput = s.native ? Math.min(context - 1, 4096) : 4096;
  const [sending, setSending] = useState(false);
  const stats = s.history.find(
    (r) => r.id === chat.last?.id && r.started === chat.last.started,
  );
  const pending = chat.pending != null;
  const locked = (pending && !continuous) || sending;
  function selectChat(value: string) {
    const next = choices.find(name => name === value);
    if (locked || next === slot || !next) return;
    sessionStorage.setItem("chat-slot", next);
    setSlot(next);
    setChat(restore(next));
    setPrompt(sessionStorage.getItem(chatKey("draft", next)) || "");
  }
  const live = inFlight(s);
  function chatLabel(name: ChatSlot) {
    const id = sessionStorage.getItem(chatKey("chat-id", name));
    const run = id && live.find(r => r.input?.session_id === id);
    return "Chat " + name + (run ? run.queuePosition ? " · Queued" : " · Live" : "");
  }
  const running = pending ? live.find(r => r.id === chat.pending) : null;
  const report = (running || stats)?.native;
  const decoding = draft === "auto"
    ? "Auto · Greedy and DFlash 2"
    : draft > 0
      ? (s.native?.dflash ? "DFlash 2" : "Prompt lookup")
      : "Greedy decoding";
  const feed = useRef<HTMLDivElement>(null);
  useEffect(() => {
    sessionStorage.setItem(chatKey("conversation", slot), JSON.stringify(chat));
  }, [chat, slot]);
  useEffect(() => {
    if (!pending) return;
    const r = s.history.find(
      (r) => r.id === chat.pending && r.started >= (chat.started || 0) - 1000,
    );
    if (r) {
      if (r.error) fail(r.error);
      const messages = r.output
        ? [...chat.messages, { role: "assistant" as const, content: r.output }]
        : chat.messages.slice(0, -1);
      setChat({ messages, last: { id: r.id, started: r.started } });
    } else if (!running && Date.now() - (chat.started || 0) > 5000) {
      setChat({ messages: chat.messages.slice(0, -1) });
      fail("The pending request is no longer in the console history.");
    }
  }, [s, chat]);
  useEffect(() => {
    if (feed.current) feed.current.scrollTop = feed.current.scrollHeight;
  }, [chat, running?.output]);
  async function send() {
    if (!prompt.trim() || sending || pending || busy || !s.upstream.model)
      return;
    setSending(true);
    const messages = [
      ...chat.messages,
      { role: "user" as const, content: prompt.trim() },
    ];
    try {
      const started = Date.now();
      let sessionId: string | undefined;
      if (multiple) {
        const key = chatKey("chat-id", slot);
        sessionId = sessionStorage.getItem(key) || `chat-${slot}-${crypto.randomUUID()}`;
        sessionStorage.setItem(key, sessionId);
      }
      const id = await start({
        mode: "model",
        messages,
        session_id: sessionId,
        max_tokens: max,
        ...(s.native
          ? {
              draft,
              draft_vocab: draftVocab,
              verify_window: verifyWindow && draft !== "auto" && draft < 3 ? "full" : verifyWindow,
              profile,
              cpu_expert_layers: s.native.supports_cpu_experts ? cpuLayers : undefined,
              expert_kernel: s.native.expert_kernel === "matrix"
                ? matrices ? "matrix" : "standard"
                : undefined,
              cache_prompt: true,
              cache_policy: s.native.cache_policy
                ? useAdaptive ? "adaptive" : "lru"
                : undefined,
            }
          : { temperature, cache_prompt: true }),
      });
      setChat({ messages, pending: id, started });
      setPrompt("");
      sessionStorage.removeItem(chatKey("draft", slot));
    } catch (e) {
      fail(String(e));
    } finally {
      setSending(false);
    }
  }
  return (
    <section className="chat panel">
      <div className="block-head">
        <h3>{s.upstream.model || "Chat"}</h3>
        {choices.length > 2 ? (
          <select className="chat-picker" aria-label="Native conversations" disabled={locked}
            value={slot} onChange={e => selectChat(e.target.value)}>
            {choices.map(name => <option value={name} key={name}>{chatLabel(name)}</option>)}
          </select>
        ) : multiple && (
          <Tabs value={slot} onValueChange={selectChat}>
            <TabsList aria-label="Native conversations">
              {choices.map((name) => (
                <TabsTrigger key={name} value={name} disabled={locked}>
                  {chatLabel(name)}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>
        )}
        <div className="actions">
          <Button
            size="sm"
            variant="outline"
            onClick={() => setSettings(!settings)}
          >
            <SlidersHorizontal />
            Settings
          </Button>
          <Button
            size="sm"
            variant="outline"
            disabled={pending || sending}
            onClick={() => {
              setChat({ messages: [] });
              setPrompt("");
              sessionStorage.removeItem(chatKey("draft", slot));
            }}
          >
            <Plus />
            New chat
          </Button>
        </div>
      </div>
      {settings && (
        <div className="settings">
          <label>
            Max output tokens
            <Input
              type="number"
              value={max}
              min={1}
              max={maxOutput}
              onChange={(e) => setMax(Number(e.target.value))}
            />
          </label>
          {s.native?.supports_auto_draft ? (
            <label>
              DFlash 2
              <select
                value={draft}
                onChange={(e) =>
                  setDraft(e.target.value === "auto" ? "auto" : Number(e.target.value))
                }
              >
                <option value={0}>Off · Greedy</option>
                <option value="auto">Auto</option>
                {Array.from({ length: maxDraft }, (_, i) => (
                  <option key={i} value={i + 1}>
                    {verifyWindow === "adaptive" && i >= 2 ? "Up to" : "Fixed ·"} {i + 1} {i === 0 ? "token" : "tokens"}
                  </option>
                ))}
              </select>
            </label>
          ) : s.native ? (
            <label>
              {s.native.dflash ? "DFlash 2 tokens" : "Lookup tokens"} (0–{maxDraft})
              <Input
                value={draft}
                title="Set to zero for ordinary greedy decoding"
                type="number"
                min={0}
                max={maxDraft}
                onChange={(e) => setDraft(Number(e.target.value))}
              />
            </label>
          ) : (
            <label>
              Temperature
              <Input
                value={temperature}
                type="number"
                step="0.1"
                min={0}
                max={2}
                onChange={(e) => setTemperature(Number(e.target.value))}
              />
            </label>
          )}
          {s.native?.supports_cpu_experts && (
            <label title="Computes first-use cold experts on the CPU during decode. Reduces weight transfers and may slow generation. Changing this resets prefix reuse.">
              CPU experts · experimental
              <select
                value={cpuLayers}
                onChange={(e) => setCpuLayers(Number(e.target.value))}
              >
                <option value={0}>Off · GPU only</option>
                <option value={4}>Last 4 layers</option>
                <option value={40}>All 40 layers</option>
              </select>
            </label>
          )}
          {s.native?.expert_kernel === "matrix" && (
            <label title="Groups tokens that share an expert during prefill. Changing this resets prefix reuse.">
              Prompt experts
              <select
                value={matrices ? "matrix" : "standard"}
                onChange={(e) => setMatrices(e.target.value === "matrix")}
              >
                <option value="matrix">Matrix · FP16</option>
                <option value="standard">Standard · FP32</option>
              </select>
            </label>
          )}
          {draftVocab && (
            <label className="draft-vocab" title="Only DFlash proposals use this vocabulary. Qwen4 verifies each proposal against all 248,320 tokens.">
              Draft vocabulary
              <select
                value={draftVocab}
                onChange={(e) => setVocab(e.target.value as DraftVocab)}
              >
                <option value="full">Full · 248K</option>
                <option value="reduced">Reduced · 24K+</option>
                <option value="guarded">Guarded</option>
              </select>
            </label>
          )}
          {s.native?.cache_policy && (
            <label className="profile-option">
              <input
                type="checkbox"
                checked={useAdaptive}
                onChange={(e) => setAdaptive(e.target.checked)}
              />
              Adaptive expert cache
            </label>
          )}
          {verifyWindow && (draft === "auto" || draft >= 3) && (
            <label className="profile-option verify-window" title="DFlash 2 can shorten weak drafts before Qwen4 checks them. Every output token is still verified.">
              <input
                type="checkbox"
                checked={verifyWindow === "adaptive"}
                onChange={(e) => setWindowPolicy(e.target.checked ? "adaptive" : "full")}
              />
              Adaptive verification
            </label>
          )}
          {!!s.native?.prefill_batch && (
            <label className="profile-option">
              <input
                type="checkbox"
                checked={profile}
                onChange={(e) => setProfile(e.target.checked)}
              />
              Profile stages
            </label>
          )}
        </div>
      )}
      <div className="chat-feed" ref={feed}>
        {settings && verifyWindow === "adaptive" && (draft === "auto" || draft >= 3) && (
          <p className="subtle">
            Low-confidence drafts can be shortened or skipped. Qwen4 still checks every output token.
          </p>
        )}
        {settings && draftVocab && draftVocab !== "full" && (
          <p className="subtle">
            {draftVocab === "guarded"
              ? "Guarded starts with all tokens and uses a shorter list when it covers recent text."
              : "Reduced uses 24K tokens plus tokens from this chat. Uncommon terms may slow decoding."}
            {" "}Qwen4 always verifies against the full vocabulary.
          </p>
        )}
        {settings && matrices && s.native?.expert_kernel === "matrix" && (
          <p className="subtle">
            FP16 expert matrices can speed up long prompts and may change wording.
          </p>
        )}
        {!chat.messages.length && (
          <p className="empty">
            {s.upstream.model
              ? s.native
                ? s.native.context_length === null
                  ? `Native wgpu · ${decoding} · Context set on load`
                  : `Native wgpu · ${decoding} · ${fmt(context)} tokens including chat history`
                : "Send a prompt to start a local conversation."
              : "Load a model to start chatting."}
          </p>
        )}
        <Transcript messages={chat.messages} />
        {pending && (
          <Transcript
            messages={[
              {
                role: "assistant",
                content:
                  running?.output ||
                  (running?.queuePosition ? "Queued · position " + running.queuePosition : running?.native
                    ? "Reading prompt · " +
                      (running.native.processed +
                        (running.native.cached || 0)) +
                      " / " +
                      running.native.prompt_tokens +
                      (running.native.prefill_layer
                        ? " · Layer " + running.native.prefill_layer + " / 40"
                        : "")
                    : "Processing prompt…"),
              },
            ]}
          />
        )}
        {(running || stats) && (
          <div className="meta">
            {fmt((running || stats)?.timings?.predicted_n)} tokens ·{" "}
            {fmt((running || stats)?.timings?.predicted_per_second, 2)} tok/s{" "}
            {!!report?.cached && `· ${fmt(report.cached)} tokens reused `}
            {!!report?.cpu_expert_layers && `· ${fmt(report.cpu_experts)} CPU expert calls `}
            {report?.neural_draft && !!report.proposed &&
              `· DFlash 2 · ${fmt(report.accepted)} / ${fmt(report.proposed)} accepted `}
            {!!report?.draft_calls && report.draft_vocab &&
              `· ${draftVocabLabels[report.draft_vocab]} draft vocabulary `}
            {report?.neural_draft && report.verify_window === "adaptive" &&
              `· ${fmt(report.skipped_proposals)} proposals skipped `}
            {report?.auto_draft && (
              <div>
                Auto · {report.auto_draft.last_drafted == null
                  ? "Waiting for decode"
                  : `Last step ${report.auto_draft.last_drafted ? "DFlash 2" : "greedy"}`}
                {" "}· {switches(report.auto_draft)}
              </div>
            )}
            {stats?.cancelled && !pending ? "· Stopped" : ""}
          </div>
        )}
      </div>
      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
      >
        <Textarea
          aria-label="Message"
          placeholder="Message the local model…"
          value={prompt}
          rows={2}
          onKeyDown={(e) => {
            if (
              e.key === "Enter" &&
              !e.shiftKey &&
              !e.nativeEvent.isComposing
            ) {
              e.preventDefault();
              e.currentTarget.form?.requestSubmit();
            }
          }}
          onChange={(e) => {
            setPrompt(e.target.value);
            sessionStorage.setItem(chatKey("draft", slot), e.target.value);
          }}
        />
        {pending ? (
          <Button
            type="button"
            variant="secondary"
            onClick={() =>
              post("cancel", { id: chat.pending }).catch((e) => fail(e.message))
            }
          >
            <Square />
            Stop
          </Button>
        ) : (
          <Button
            type="submit"
            disabled={
              !s.upstream.model ||
              sending ||
              busy ||
              !prompt.trim() ||
              max < 1 ||
              max > maxOutput ||
              !Number.isInteger(max) ||
              (draft === "auto"
                ? !s.native?.supports_auto_draft
                : draft < 0 || draft > maxDraft || !Number.isInteger(draft)) ||
              temperature < 0 ||
              temperature > 2
            }
          >
            <ArrowUp />
            Send
          </Button>
        )}
      </form>
    </section>
  );
}
