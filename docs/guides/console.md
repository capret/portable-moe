# Local monitoring console

[Documentation](../README.md) / [Project](../../README.md)

## Monitoring console

The console is a React and TypeScript app built with Vite, Tailwind and shadcn/ui. From the project root, build the single-file frontend once with Node 24 and pnpm 12. Rebuild after changing the UI. Rust serves the result on **http://127.0.0.1:8742**.

```powershell
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
```

For the Rust engine, start the console on a free local port. Use the model dropdown to release GPU memory or reload the model. The routing panel groups 32 experts per cell and eight cells per layer. Hover to inspect selection counts and residency. The Requests result view includes cache counts, draft acceptance, full and partial state commit counts and generated IDs. Chat settings control cache policy, draft length and profiling. The native HTTP service accepts console jobs at `POST /api/runs` and reports progress at `GET /api/state`. The OpenAI-compatible endpoint is available only with the separate reference server.

```powershell
cargo run --release --locked -- console --native --port 8744
# From a second terminal after the model shows Ready
python tools/smoke_qwen.py --native --port 8744 --output artifacts/results/qwen4-native-smoke.json
```

With the checkpoint and Windows Vulkan binaries in the default directories, run `cargo run --release --locked -- console --managed` to launch both processes. The model dropdown loads and unloads Qwen4 and copies the local API address. On Windows, closing the managed console also releases the model process. If you already started the server with `tools/start_qwen_server.ps1`, use `cargo run --release --locked -- console` to attach to it. The native expert tab works independently.

- **Console** shows live or per-request rates, the queue, slots, prompt cache, hardware, logs and the native expert test. Use keys 1–5 to switch panels or L for logs. Click the totals in the footer to estimate costs with local prices. The Windows sampler reads system counters and supported AMD ADL sensors. Missing measurements appear as a dash.
- **Requests** keeps 48 console runs in memory and exposes their transcript, session ID, JSON input, output and timings. Use J and K to select a run, 1–3 to change the detail view, and C to copy. Clearing this history preserves server totals.
- **Chat** stores transcripts and unsent drafts in the current browser tab. Continuous mode lets you switch between up to eight conversations during generation. **New chat** clears the selected transcript and draft. Send a stable `session_id` with full message history to use [prefix caching](../benchmarks/radeon/amd-sessions.md) from an API client.
- **Benchmark** runs conversational, structured, prose and long-prompt tests with prompt caching disabled. The local fixtures fit the 4,096-token context. Export the timings with **Save JSON**. **Share** produces a PNG of peak rates in the retained request history.

Managed mode parses the last 100 completed tasks from llama.cpp timing logs, including direct API requests. The inspector can show message bodies only for console requests. The placement grid groups routed expert weights by transformer layer using startup device assignments and tensor buffer overrides. Each group represents one layer. The llama.cpp placement grid is static. The native routing panel uses live selection counts from Rust. [Basalt console source](https://github.com/jesdga95/basalt/tree/main/serve/web)

Use `console --port 8742 --llama-port 8743 --expert PATH` to select another loopback port or expert file. The standalone launcher accepts `-Port`, `-ServerExe` and `-FirstShard`. For frontend development, keep the Rust console on its default port and run `pnpm --dir web dev`. Vite proxies local API requests to Rust. Run `pnpm --dir web check` for TypeScript diagnostics.
