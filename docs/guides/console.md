# Local monitoring console

[Documentation](../README.md) · [Native model setup](native.md) · [Serving settings](serving.md)

The Rust server provides the local API and serves a React and TypeScript interface built with Vite, Tailwind and shadcn/ui. Native mode runs one selected Qwen checkpoint directly. Reference mode monitors a separate llama.cpp server.

## Start the native console

Download the [Qwen4 shards](native.md#native-qwen4-generation) or a [Qwen3.5 or Qwen3.6 GGUF](native.md#qwen35-and-qwen36) first. From the project root, build the web app with Node.js 24 and pnpm 12. Repeat the build after changing the UI.

```powershell
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
cargo run --release --locked -- console --native --port 8744 --slots adaptive --max-running auto
```

### Choose a checkpoint

The console loads the three supported MoE models. [Dense Qwen3.8-27B](native.md#qwen38-27b) runs through the native CLI.

At startup the console checks `artifacts/qwen4-q2k`, `artifacts/qwen36-q2k` and `artifacts/qwen35-q2k` in that order. It loads the first recognized checkpoint. Add `--start-unloaded` to choose before loading. Restart after adding a new model on disk.

Open the model menu, select **Unload model** if necessary, then **Load model**. Choose a name under **Model · Q2_K**. The size shown is the file size on disk. Only one model occupies GPU memory at a time. Unloading clears its KV state and expert cache.

To pin one checkpoint, add `--dir artifacts/qwen36-q2k` or pass a supported GGUF file. Starting with `--dflash` limits the catalog to Qwen4. The separate Burn expert demo always uses its own Qwen4 slice.

For automation, `GET /api/state` returns `native.checkpoints` and `native.checkpoint`. Once unloaded, send `{"load":true,"checkpoint":"Qwen3.6-35B-A3B"}` to `POST /api/model`. The server accepts only a name from its startup catalog.

Open [localhost:8744](http://127.0.0.1:8744). The model menu loads or unloads the engine. The example lets the engine [size the expert cache](caching.md#adaptive-vram-and-bounded-host-caching) and [choose concurrency](continuous.md#choosing-concurrency). Adaptive sizing is the default. Use `--slots 64 --max-running 1` for a fixed cache and one running request.

## Inspect a request

1. In **Chat**, send a message. Choose the cache policy, draft length and optional [stage profiling](kernels.md#profiling) in **Settings**.
2. In **Console**, watch prompt processing and generation separately. Each cell of the native expert grid covers 32 experts. Hover over a cell to see selections and residency. Each layer has eight cells.
3. In **Requests**, open the result to check input and output tokens, cache misses, accepted drafts, state commits and timings. The console retains 48 runs in memory. Clearing the list preserves server totals.

**Console** shows live or per-request rates, the queue, slots, prompt cache, hardware, logs and the native expert test. Use keys 1–5 to switch panels or L for logs. Click the totals in the footer to estimate costs with local prices. The Windows sampler reads system counters and supported AMD ADL sensors. Missing measurements appear as a dash.

**Chat** stores transcripts and unsent drafts in the current browser tab. Continuous mode lets you switch between up to eight conversations during generation. **New chat** clears the selected transcript and draft. Send a stable `session_id` with full message history to use [prefix caching](continuous.md#pool-and-scheduling-rules) from an API client.

**Benchmark** runs conversational, structured, prose and long-prompt tests with prompt caching disabled. The local fixtures fit a 4,096-token context. Export the timings with **Save JSON**. **Share** produces a PNG of peak rates in the retained request history.

## Local API

The native service accepts jobs at `POST /api/runs` and reports progress at `GET /api/state`. Use `POST /api/model` to [configure a stopped engine](context.md#api-and-diagnostics). The OpenAI-compatible endpoint requires the separate reference server.

When the model shows **Ready**, use a second terminal to check an arithmetic answer and an inventory lookup.

```powershell
python tools/smoke_qwen.py --native --port 8744 --output artifacts/results/qwen4-native-smoke.json
```

## Monitor llama.cpp

With the [Windows Vulkan binaries](measurements.md#llamacpp-vulkan) and checkpoint in their default directories, run `cargo run --release --locked -- console --managed`. The model menu controls the server and provides its local API address. Closing the managed console on Windows also releases the model process.

To attach to a server started by [the standalone launcher](../../tools/start_qwen_server.ps1), run `cargo run --release --locked -- console`. Use `--llama-port` to override port 8743.

Managed mode parses the last 100 completed tasks from the llama.cpp timing logs. Direct API requests appear in the timings. Message bodies are available only for requests made through the console. The placement grid shows one layer per group using startup device assignments and buffer overrides. Only native mode provides live expert selections.

## Frontend development

Start the Rust console on its default port, 8742, then run `pnpm --dir web dev`. Vite proxies local API requests to Rust. Run `pnpm --dir web check` for TypeScript diagnostics. The [Basalt web console](https://github.com/jesdga95/basalt/tree/main/serve/web) is a design reference.
