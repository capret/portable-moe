# Local monitoring console

[Documentation](../README.md) · [Native model setup](native.md) · [Serving settings](serving.md)

The Rust server hosts a React interface built with TypeScript, Vite, Tailwind and shadcn/ui. Use **native mode** to run a Qwen MoE model in portable-moe. Use [reference mode](#monitor-llamacpp) to monitor a separate llama.cpp server.

## Start the native console

Download [Qwen4](native.md#native-qwen4-generation) or one of the [Qwen3.6 and Qwen3.5 checkpoints](native.md#qwen35-and-qwen36). Dense [Qwen3.8-27B](native.md#qwen38-27b) runs through the CLI only. From the project root, use Node.js 24 and pnpm 12 to build the web app. Rebuild after changing the UI.

```sh
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
cargo run --release --locked -- console --native --port 8744 --max-running auto --start-unloaded
```

Open [127.0.0.1:8744](http://127.0.0.1:8744). The server listens on loopback. This example sets the port to 8744 and waits for you to select a model. Omitting `--port` uses 8742.

### Choose a checkpoint

1. Open the model menu and choose **Load model**. Under **Model · Q2_K**, select a checkpoint. The size shown is the file size on disk.
2. Review the [memory settings](serving.md) and load the model. Wait for **Ready** before sending a message.
3. To switch, choose **Unload model** first. This releases the active model and clears its KV state and expert cache.

At startup the console checks `artifacts/qwen4-q2k`, `artifacts/qwen36-q2k` and `artifacts/qwen35-q2k` in order. Restart after adding files. Omit `--start-unloaded` to load the first recognized checkpoint automatically.

| Goal | Startup option |
| --- | --- |
| Use just one checkpoint | Add `--dir artifacts/qwen36-q2k` or pass a supported GGUF path. |
| Enable [DFlash 2](native.md#optional-dflash-2-decoding) | Add `--dflash` after downloading the draft weights. Only Qwen4 appears in the picker. |
| Set the number of simultaneous requests | The example uses [`--max-running auto`](continuous.md#choosing-concurrency). Use `--max-running 1` for sequential requests. |
| Set the expert cache size | The default is [`--slots adaptive`](caching.md#adaptive-vram-and-bounded-host-caching). Use `--slots 64` for a fixed budget. |

## Inspect a request

1. In **Chat**, send a message. Choose the cache policy, draft length and optional [stage profiling](kernels.md#profiling) in **Settings**.
2. In **Console**, watch prompt processing and generation separately. Each cell of the native expert grid covers 32 experts. Hover over a cell to see selections and residency. Each layer has eight cells.
3. In **Requests**, open the result to check input and output tokens, cache misses, accepted drafts, state commits and timings. The console retains 48 runs in memory. Clearing the list preserves server totals.

**Console** shows live or per-request rates, the queue, slots, prompt cache, hardware, logs and the native expert test. Use keys 1–5 to switch panels or L for logs. Click the totals in the footer to estimate costs with local prices. The Windows sampler reads system counters and supported AMD ADL sensors. Missing measurements appear as a dash.

**Chat** stores transcripts and unsent drafts in the current browser tab. Continuous mode lets you switch between up to eight conversations during generation. **New chat** clears the selected transcript and draft. Send a stable `session_id` with full message history to use [prefix caching](continuous.md#pool-and-scheduling-rules) from an API client.

**Benchmark** runs conversational, structured, prose and long-prompt tests with prompt caching disabled. The local fixtures fit a 4,096-token context. Export the timings with **Save JSON**. **Share** produces a PNG of peak rates in the retained request history.

## Local API

The native service accepts jobs at `POST /api/runs` and reports progress at `GET /api/state`. Use `POST /api/model` to [configure a stopped engine](context.md#api-and-diagnostics). The OpenAI-compatible endpoint requires the separate reference server.

To automate model selection, read `native.checkpoints` and `native.checkpoint` from `GET /api/state`. When the engine is unloaded, send `{"load":true,"checkpoint":"Qwen3.6-35B-A3B"}` to `POST /api/model`. The name must match the startup catalog.

With Qwen4 showing **Ready** on port 8744, use a second terminal to check an arithmetic answer and an inventory lookup.

```powershell
python tools/smoke_qwen.py --native --port 8744 --output artifacts/results/qwen4-native-smoke.json
```

## Monitor llama.cpp

With the [Windows Vulkan binaries](measurements.md#llamacpp-vulkan) and checkpoint in their default directories, run `cargo run --release --locked -- console --managed`. The model menu controls the server and provides its local API address. Closing the managed console on Windows also releases the model process.

To attach to a server started by [the standalone launcher](../../tools/start_qwen_server.ps1), run `cargo run --release --locked -- console`. Use `--llama-port` to override port 8743.

Managed mode parses the last 100 completed tasks from the llama.cpp timing logs. Direct API requests appear in the timings. Message bodies are available only for requests made through the console. The placement grid shows one layer per group using startup device assignments and buffer overrides. Only native mode provides live expert selections.

## Frontend development

Start the Rust console on its default port, 8742, then run `pnpm --dir web dev`. Vite proxies local API requests to Rust. Run `pnpm --dir web check` for TypeScript diagnostics. The [Basalt web console](https://github.com/jesdga95/basalt/tree/main/serve/web) is a design reference.
