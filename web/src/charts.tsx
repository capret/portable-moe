import { useId, useState } from "react";
import { ArrowDownLeft, ArrowUpRight, Boxes, Clock3, Info } from "lucide-react";
import {
  Tooltip,
  TooltipTrigger,
  TooltipContent,
} from "@/components/ui/tooltip";
import { activeRuns, best, fmt, rows, time, type State } from "./lib/api";

export function Hint({ text }: { text: string }) {
  return (
    <Tooltip>
      <TooltipTrigger aria-label={text} className="hint">
        <Info size={13} />
      </TooltipTrigger>
      <TooltipContent className="max-w-72">{text}</TooltipContent>
    </Tooltip>
  );
}

export function Spark({
  values,
  labels,
  color = "var(--lime)",
  unit = "",
  ceiling = 0,
}: {
  values: number[];
  labels?: string[];
  color?: string;
  unit?: string;
  ceiling?: number;
}) {
  const id = useId();
  const [hover, setHover] = useState<number | null>(null);
  const width = 360,
    bottom = 96;
  const max = Math.max(1, ceiling, ...values.filter(Number.isFinite));
  const points = values.map((value, i) => [
    3 + ((width - 6) * i) / Math.max(1, values.length - 1),
    bottom - (85 * (Number.isFinite(value) ? value : 0)) / max,
  ]);
  const line = points
    .map(([x, y], i) => (i ? "L" : "M") + x + " " + y)
    .join(" ");
  const selected = hover == null ? null : points[hover];
  const last = points.at(-1);
  return (
    <div
      className="spark"
      onPointerLeave={() => setHover(null)}
      onPointerMove={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        setHover(
          Math.round(
            Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) *
              (points.length - 1),
          ),
        );
      }}
    >
      <svg viewBox="0 0 360 100" preserveAspectRatio="none" aria-hidden>
        <defs>
          <linearGradient id={id} x2="0" y2="1">
            <stop stopColor={color} stopOpacity=".24" />
            <stop offset="1" stopColor={color} stopOpacity=".015" />
          </linearGradient>
        </defs>
        {[16, 43, 70, 96].map((y) => (
          <path
            key={y}
            d={"M0 " + y + " H360"}
            stroke="var(--line)"
            strokeDasharray={y === 96 ? "" : "3 4"}
          />
        ))}
        {last && (
          <>
            <path
              d={line + " L" + last[0] + " 96 L3 96Z"}
              fill={"url(#" + id + ")"}
            />
            <path
              d={line}
              fill="none"
              stroke={color}
              strokeWidth="1.8"
              strokeLinejoin="round"
              vectorEffect="non-scaling-stroke"
            />
            {selected && (
              <path
                d={"M" + selected[0] + " 0V96"}
                stroke="#737c84"
                strokeDasharray="3 3"
              />
            )}
            <circle
              cx={(selected || last)[0]}
              cy={(selected || last)[1]}
              r="2.8"
              fill={color}
            />
          </>
        )}
      </svg>
      {!last && <span className="empty-plot">Waiting for samples</span>}
      {selected && hover != null && (
        <div
          className="plot-tip"
          style={{ left: Math.max(17, Math.min(83, selected[0] / 3.6)) + "%" }}
        >
          {labels?.[hover]} · {fmt(values[hover], 2)} {unit}
        </div>
      )}
    </div>
  );
}

function Metric({
  s,
  kind,
  live,
}: {
  s: State;
  kind: "decode" | "prefill";
  live: boolean;
}) {
  const decode = kind === "decode",
    Icon = decode ? ArrowUpRight : ArrowDownLeft;
  const history = rows(s),
    recent = history.slice(0, 24).reverse();
  const running = activeRuns(s);
  const rate = decode
    ? running.reduce((total, r) => total + (r.timings?.predicted_per_second || 0), 0)
    : running.find(r => r.timings?.prompt_per_second)?.timings?.prompt_per_second;
  const last = history.find((r) => Number.isFinite(r[kind]));
  const largeRead = !decode
    ? history.find((r) => r.prompt >= 512 && Number.isFinite(r.prefill))
    : undefined;
  const activeRate = rate || (s.upstream.busy_slots && s.series.at(-1)?.[kind]);
  const current = activeRate || largeRead?.prefill || last?.[kind];
  const values = live
    ? s.series.map((p) => p[kind])
    : recent.map((p) => p[kind]);
  const labels = (live ? s.series : recent).map((p) => time(p.time));
  return (
    <section className={"metric " + kind}>
      <div className="line">
        <h2>
          <Icon size={17} />
          {decode ? (running.length > 1 ? `Decode · ${running.length} slots` : "Decode") : "Prefill"}
        </h2>
        <span className="subtle">
          {activeRate
            ? "Live"
            : largeRead
              ? "Last read · " + fmt(largeRead.prompt) + " tokens"
              : "Last request"}
        </span>
      </div>
      <div className="reading">
        <b>{fmt(current, decode ? 2 : 1)}</b>
        <span>tok/s</span>
      </div>
      <Spark
        values={values}
        labels={labels}
        color={decode ? "var(--lime)" : "var(--iris)"}
        unit="tok/s"
      />
      <div className="line chart-foot">
        <span>{live ? "60s window" : recent.length + " requests"}</span>
        <span>
          Peak <b>{fmt(best(history, kind))}</b> tok/s
        </span>
      </div>
    </section>
  );
}

function Routing({ data }: { data: NonNullable<State["native"]> }) {
  const [over, setOver] = useState<number>();
  const layers = data.layers;
  const selected = over == null ? undefined : layers[over];
  const hits = layers.reduce((n, l) => n + l.hits, 0);
  const total = hits + layers.reduce((n, l) => n + l.misses, 0);
  const resident = layers.reduce((n, l) => n + l.resident.length, 0);
  const capacity = layers.reduce((n, l) => n + (l.capacity ?? data.slots), 0);
  const bins = layers.map((layer) =>
    Array.from({ length: 8 }, (_, i) => {
      const lo = i * 32;
      const contains = (v: number) => v >= lo && v < lo + 32;
      return {
        count: layer.counts.slice(lo, lo + 32).reduce((a, b) => a + b, 0),
        latest: layer.latest.some(contains),
        resident: layer.resident.filter(contains).length,
      };
    }),
  );
  const peak = Math.max(1, ...bins.flat().map((b) => b.count));
  return (
    <section className="expert-map">
      <div className="line">
        <h2>
          <Boxes size={17} />
          Expert routing
        </h2>
        <Hint text="Each block is a layer. Each cell groups 32 experts. Green intensity shows selections in the current or last request, including verification and replay. Amber marks the latest batch. A cache hit reuses an uploaded expert." />
      </div>
      <div className="legend routing-stats">
        <span>
          Cache hits <b>{total ? fmt((100 * hits) / total) + "%" : "—"}</b>
        </span>
        <span>
          Resident <b>{fmt(resident)}{capacity ? " / " + fmt(capacity) : ""}</b>
        </span>
      </div>
      <div className="map" onPointerLeave={() => setOver(undefined)}>
        {bins.map((row, i) => (
          <div
            key={i}
            onPointerEnter={() => setOver(i)}
            onClick={() => setOver(i)}
            aria-label={`Layer ${i}, ${layers[i].capacity ?? data.slots} slots`}
          >
            {row.map((b, j) => (
              <i
                key={j}
                title={
                  "Layer " +
                  i +
                  " · Experts " +
                  32 * j +
                  "–" +
                  (32 * j + 31) +
                  " · " +
                  b.count +
                  " selections · " +
                  b.resident +
                  " resident · " +
                  (layers[i].capacity ?? data.slots) +
                  " slots in layer"
                }
                style={{
                  background: b.latest
                    ? "#ffbd6e"
                    : b.count
                      ? "color-mix(in srgb, var(--lime) " +
                        (12 + 88 * Math.sqrt(b.count / peak)) +
                        "%, #21272b)"
                      : undefined,
                }}
              />
            ))}
          </div>
        ))}
      </div>
      <div className="chart-foot">
        {selected
          ? "Layer " +
            over +
            " · " +
            selected.resident.length + "/" + (selected.capacity ?? data.slots) +
            " slots · " +
            selected.hits +
            " hits · " +
            (selected.misses - (selected.cpu_experts ?? 0)) +
            " uploads" +
            (selected.cpu_experts ? " · " + selected.cpu_experts + " CPU" : "")
          : total
            ? data.cache_layout && data.cache_layout !== "uniform"
              ? "Select a layer to see its expert capacity"
              : "32 experts per cell · Amber marks latest batch"
            : "Run a prompt to see layer activity"}
      </div>
    </section>
  );
}

function Experts({ s }: { s: State }) {
  const p = s.engine.placement;
  const [over, setOver] = useState<number | null>(null);
  const cells = Object.keys(p.layers)
    .map(Number)
    .filter((i) => p.count == null || i < p.count);
  const device = (i: number) => p.overrides[i] || p.layers[i];
  const host = (i: number) => /CPU|host/i.test(device(i));
  const cpu = cells.filter(host).length;
  const gpu = cells.length - cpu;
  const vram = s.hardware?.vram,
    total = s.hardware?.vram_total;
  return (
    <section className="expert-map">
      <div className="line">
        <h2>
          <Boxes size={17} />
          {cells.length ? "Expert placement" : "GPU memory"}
        </h2>
        <Hint
          text={
            cells.length
              ? "Each group represents one layer. Colors show the device assigned to its expert weights at load time. Hover for layer details. Routing frequencies are unavailable."
              : "Windows reports dedicated GPU memory for the entire adapter. Layer placement becomes available when the console starts the model."
          }
        />
      </div>
      {cells.length ? (
        <>
          <div className="legend">
            <span>
              <i className="dot green" />
              GPU <b>{gpu}</b>
            </span>
            <span>
              <i className="dot purple" />
              Host <b>{cpu}</b>
            </span>
            <small>layers</small>
          </div>
          <div className="map" onPointerLeave={() => setOver(null)}>
            {cells.map((i) => (
              <div
                key={i}
                onPointerEnter={() => setOver(i)}
                className={host(i) ? "host" : "device"}
                title={"Layer " + i + " · " + device(i)}
              >
                {Array.from({ length: 8 }, (_, j) => (
                  <i key={j} />
                ))}
              </div>
            ))}
          </div>
          <div className="chart-foot">
            {over != null
              ? "Layer " + over + " · " + device(over)
              : p.experts
                ? fmt(p.experts) +
                  " experts per layer · " +
                  fmt(p.selected) +
                  " selected per token"
                : cells.length + " layers · placement at load"}
          </div>
        </>
      ) : (
        <>
          <div className="reading">
            <b>{vram == null ? "—" : fmt(vram / 2 ** 30, 2)}</b>GiB
          </div>
          <div className="memory-map">
            {Array.from({ length: 100 }, (_, i) => (
              <i
                key={i}
                className={
                  vram && total && i < (vram / total) * 100 ? "used" : ""
                }
              />
            ))}
          </div>
          <div className="chart-foot">
            {s.hardware?.gpu || "Waiting for hardware"}
          </div>
        </>
      )}
    </section>
  );
}
export function Hero({ s }: { s: State }) {
  const [live, setLive] = useState(false);
  return (
    <div className="hero panel">
      <Metric kind="decode" s={s} live={live} />
      <Metric kind="prefill" s={s} live={live} />
      {s.native?.layers.length ? (
        <Routing data={s.native} />
      ) : (
        <Experts s={s} />
      )}
      <button
        className="chart-switch"
        onClick={() => setLive(!live)}
        aria-label="Switch chart time range"
      >
        <Clock3 size={13} />
        {live ? "Show requests" : "Live · 60s"}
      </button>
    </div>
  );
}
