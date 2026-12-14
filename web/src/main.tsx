import { createRoot } from "react-dom/client";
import { useState, useEffect } from "react";
import {
  Activity,
  ChevronDown,
  Clipboard,
  Cpu,
  Ellipsis,
  Gauge,
  Layers,
  List,
  MessageSquare,
  Power,
  Share2,
  Terminal,
  Wallet,
  X,
  Workflow,
} from "lucide-react";
import "@fontsource/ibm-plex-mono/latin-400.css";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuTrigger,
  DropdownMenuContent,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuItem,
} from "@/components/ui/dropdown-menu";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { TooltipProvider } from "@/components/ui/tooltip";
import { useTelemetry, start, rows, fmt, inFlight } from "./lib/api";
import { Hero } from "./charts";
import { Overview, Slots, Hardware, Logs, Expert } from "./panels";
import { Chat, Inspector } from "./requests";
import { Actions, type Action } from "./actions";
import "./styles.css";

const tabs = [
  ["req", "Requests", Activity],
  ["slots", "Slots", Layers],
  ["hw", "Hardware", Cpu],
  ["logs", "Logs", Terminal],
  ["expert", "Native expert", Workflow],
] as const;
function locationState() {
  const requested = new URLSearchParams(location.hash.slice(1)).get("tab");
  return {
    page:
      location.pathname === "/api-monitor"
        ? "Requests"
        : location.pathname === "/chat"
          ? "Chat"
          : "Console",
    tab: tabs.some((t) => t[0] === requested) ? requested! : "req",
  };
}
function navigate(page: string, tab = "req") {
  history.pushState(
    null,
    "",
    page === "Chat"
      ? "/chat"
      : page === "Requests"
        ? "/api-monitor"
        : "/#tab=" + tab,
  );
  window.dispatchEvent(new Event("popstate"));
}
function App() {
  const { state: s, online, logs } = useTelemetry();
  const [{ page, tab }, setPage] = useState(locationState);
  const [action, setAction] = useState<Action | null>(null),
    [notice, setNotice] = useState("");
  useEffect(() => {
    const sync = () => setPage(locationState());
    const key = (e: KeyboardEvent) => {
      if (
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        action ||
        page !== "Console" ||
        (e.target as HTMLElement).matches("input, textarea")
      )
        return;
      const target =
        e.key.toLowerCase() === "l" ? "logs" : tabs[Number(e.key) - 1]?.[0];
      if (target) navigate("Console", target);
    };
    window.addEventListener("popstate", sync);
    window.addEventListener("hashchange", sync);
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("popstate", sync);
      window.removeEventListener("hashchange", sync);
      window.removeEventListener("keydown", key);
    };
  }, [action, page]);
  useEffect(() => {
    if (notice) {
      const id = setTimeout(() => setNotice(""), 5000);
      return () => clearTimeout(id);
    }
  }, [notice]);
  if (!s)
    return (
      <div className="empty">
        {online
          ? "Connecting to Portable MoE…"
          : "Console unavailable · Reconnecting…"}
      </div>
    );
  const u = s.upstream,
    records = rows(s),
    managed = s.engine.managed;
  const status = !online
    ? "Reconnecting"
    : u.model
      ? "Ready"
      : managed && s.engine.wanted
        ? "Loading"
        : s.engine.error
          ? "Error"
          : "Offline";
  const address = s.native
    ? location.origin + "/api/runs"
    : "http://127.0.0.1:" + s.engine.port + "/v1";
  return (
    <TooltipProvider delayDuration={250}>
      <header>
        <div className="shell bar">
          <div className="brand">
            <Layers size={24} strokeWidth={2.5} />
            Portable <span>MoE</span>
          </div>
          <nav>
            {(["Console", "Requests", "Chat"] as const).map((name, i) => {
              const Icon = [Activity, List, MessageSquare][i];
              return (
                <button
                  key={name}
                  aria-current={page === name ? "page" : undefined}
                  onClick={() => navigate(name)}
                >
                  <Icon size={15} />
                  {name}
                  {name === "Requests" && (
                    <small>{s.history.length + inFlight(s).length}</small>
                  )}
                </button>
              );
            })}
          </nav>
          <div className="actions">
            <Button
              variant="outline"
              size="sm"
              disabled={!records.length}
              onClick={() => setAction("share")}
            >
              <Share2 />
              Share
            </Button>
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  aria-label="More options"
                >
                  <Ellipsis />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                <DropdownMenuItem onSelect={() => setAction("bench")}>
                  <Gauge />
                  Benchmark
                </DropdownMenuItem>
                <DropdownMenuItem onSelect={() => setAction("pricing")}>
                  <Wallet />
                  Token pricing
                </DropdownMenuItem>
                <DropdownMenuItem
                  onSelect={() => navigate("Console", "expert")}
                >
                  <Workflow />
                  Native expert test
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
        </div>
      </header>
      <main className="shell">
        <div className="title-row">
          <div className="model">
            <DropdownMenu>
              <DropdownMenuTrigger className="model-name">
                {u.model || (s.native ? s.native.checkpoint || "Native Qwen" : managed ? "Qwen4-35B-A3B" : "Model server")}
                <ChevronDown size={17} />
              </DropdownMenuTrigger>
              <DropdownMenuContent align="start">
                <DropdownMenuLabel>{address}</DropdownMenuLabel>
                <DropdownMenuItem
                  onSelect={() =>
                    navigator.clipboard
                      .writeText(address)
                      .then(() => setNotice("API address copied"))
                      .catch(() => setNotice(address))
                  }
                >
                  <Clipboard />
                  {s.native ? "Copy local runs endpoint" : "Copy API address"}
                </DropdownMenuItem>
                {managed && (
                  <>
                    <DropdownMenuSeparator />
                    <DropdownMenuItem
                      disabled={!!s.active || !!u.busy_slots || !!u.queued}
                      onSelect={() => setAction("model")}
                    >
                      <Power />
                      {s.engine.wanted ? "Unload model" : "Load model"}
                    </DropdownMenuItem>
                  </>
                )}
              </DropdownMenuContent>
            </DropdownMenu>
            <span className={"badge " + (status === "Ready" ? "ready" : "")}>
              <i className="dot" />
              {status}
            </span>
            {s.active && (
              <span className="subtle">
                {s.active.mode === "expert"
                  ? "Validating"
                  : s.active.output
                    ? "Decoding"
                    : "Reading"}
              </span>
            )}
          </div>
          <div className="actions">
            <small className="context">
              {u.meta?.ftype?.split(" ")[0]}{" "}
              {u.meta ? "· " + fmt(u.meta.n_ctx) + " ctx" : ""}
            </small>
            <Button
              size="sm"
              variant="outline"
              onClick={() => setAction("bench")}
            >
              <Gauge />
              Benchmark
            </Button>
            {page !== "Chat" && (
              <Button size="sm" onClick={() => navigate("Chat")}>
                <MessageSquare />
                Open chat
              </Button>
            )}
          </div>
        </div>
        {!online && (
          <p className="amber">Disconnected · showing the last snapshot</p>
        )}
        {s.engine.error && <p className="amber">{s.engine.error}</p>}
        {page === "Console" ? (
          <>
            <Hero s={s} />
            <Tabs value={tab} onValueChange={(t) => navigate("Console", t)}>
              <TabsList variant="line" className="tab-line">
                {tabs.map(([key, name, Icon], i) => (
                  <TabsTrigger
                    key={key}
                    value={key}
                    title={name + " (" + (i + 1) + ")"}
                  >
                    <Icon />
                    {name}
                    {key === "slots" ? (
                      <small>
                        {fmt(u.busy_slots)}/{fmt(u.slot_count)}
                      </small>
                    ) : key === "req" ? (
                      <small>{records.length}</small>
                    ) : key === "logs" ? (
                      <small>{logs.length}</small>
                    ) : null}
                  </TabsTrigger>
                ))}
              </TabsList>
            </Tabs>
            {tab === "req" && (
              <Overview
                s={s}
                openRequests={() => navigate("Requests")}
                pricing={() => setAction("pricing")}
              />
            )}
            {tab === "slots" && <Slots s={s} />}
            {tab === "hw" && <Hardware s={s} />}
            {tab === "logs" && <Logs logs={logs} />}
            {tab === "expert" && (
              <Expert
                s={s}
                run={() =>
                  start({ mode: "expert" }).catch((e) => setNotice(e.message))
                }
              />
            )}
          </>
        ) : page === "Requests" ? (
          <Inspector s={s} fail={setNotice} />
        ) : (
          <Chat s={s} fail={setNotice} />
        )}
      </main>
      <footer>
        <div className="shell">
          <button onClick={() => navigate("Console", "logs")}>
            <Terminal size={14} />
            <span>{logs.at(-1) || "Waiting for server logs"}</span>
          </button>
          <button onClick={() => setAction("pricing")}>
            {fmt(u.prompt_total)} in · {fmt(u.generated_total)} out
          </button>
        </div>
      </footer>
      <Actions
        s={s}
        action={action}
        close={() => setAction(null)}
        fail={setNotice}
      />
      {notice && (
        <button className="notice" role="alert" onClick={() => setNotice("")}>
          {notice}
          <X size={16} />
        </button>
      )}
    </TooltipProvider>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
