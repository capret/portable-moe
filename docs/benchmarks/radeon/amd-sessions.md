# Two resident Qwen4 chat sessions

By default the native console keeps two independent conversation states on the GPU and executes one request at a time. Each chat has its own [context budget](../../guides/context.md), defaulting to **8,192 tokens** including the template, previous messages, new prompt and requested answer. The console still returns HTTP 409 while a request is active. [Sparse attention and extended context tests](amd-qsa.md) cover long turns. See [continuous batching](../../guides/continuous.md) for the optional scheduler with up to eight live requests and shared KV pool.

## Use the console

Open **Chat** and alternate between **Chat A** and **Chat B** after each response. Each tab retains its own transcript and unsent draft across page reloads in the same browser tab. Generation settings apply to the next turn in either chat. **New chat** resets the selected transcript and draft. The request history is separate.

The response footer shows how many tokens were reused. **Requests** shows the session ID, cache hits and input. Unloading the model releases both sets of GPU buffers. The first message after reloading the model processes the supplied conversation again.

## Use the native API

Send JSON to `POST /api/runs`. Poll `GET /api/state` for the returned request ID in `active` or `history`. Wait for the previous request to finish before submitting the next.

```json
{
  "mode": "model",
  "session_id": "math",
  "messages": [
    {"role": "user", "content": "What is 19 + 23? Answer with the number."}
  ],
  "max_tokens": 40,
  "draft": 0
}
```

You can now run a different chat using another ID. To continue the math chat, send its complete transcript including the actual model response.

```json
{
  "mode": "model",
  "session_id": "math",
  "messages": [
    {"role": "user", "content": "What is 19 + 23? Answer with the number."},
    {"role": "assistant", "content": "42"},
    {"role": "user", "content": "Now double that answer. Reply with just the new number."}
  ],
  "max_tokens": 40,
  "draft": 0
}
```

- A session ID accepts 1–64 ASCII letters, digits, dots, hyphens or underscores. It selects a cache entry. IDs appear in local request history and provide no access control.
- Named requests default to `cache_prompt: true`. Setting it to false forces fresh prefill and discards the selected prefix. Requests without an ID use the unnamed session and default to false. The CLI and existing single-session library loaders keep their original memory footprint.
- The two entries are shared across browser tabs and API clients, including the unnamed session. A third distinct ID replaces the least recently used entry when both are occupied. Sending the full transcript keeps the answer recoverable after eviction.
- Reuse requires a strict extension of the saved token IDs with compatible expert arithmetic. Editing prior messages, changing the CPU layer count or expert kernel, or enabling DFlash after greedy decoding can trigger fresh prefill. Cancellation invalidates only the selected cursor. An oversized prompt is rejected before switching.
- `native.cached` and `native.processed` on a completed run count reused and newly processed prompt tokens. The top-level `native.session_capacity` and `native.extra_session_bytes` in the state response describe configured capacity and additional loaded buffer payload. The executor continues to report one running slot.

## Implementation and memory

The console uses `Engine::load_for_chat` and `Engine::generate_chat_in`. The [session manager](../../../src/qwen4/session.rs) selects a cursor and swaps prebuilt wgpu bind groups at a turn boundary. Switching performs no KV copies or host readbacks. Each state owns its attention KV, DeltaNet matrices, convolution histories, speculative journals and optional DFlash KV. Both share weights, expert residency and eviction statistics, pipelines and transient scratch. The console materializes both sets of buffers before automatic expert cache sizing.

| Additional GPU buffer payload | FP32 KV, MiB | FP16 KV, MiB |
| --- | ---: | ---: |
| 30 recurrent layers including history | 71.25 | 71.25 |
| Verification journals including PLE | 13.43 | 13.43 |
| 10 target attention layers, full KV | 320.00 | 160.00 |
| Raw and pooled indexer keys | 50.00 | 50.00 |
| 5 DFlash layers including speculative margin | 20.08 | 10.04 |
| **Total with DFlash** | **474.76** | **304.72** |

The extra session at 8K uses 497,823,744 bytes with FP32 KV or 319,524,864 bytes with [FP16 KV](amd-kv.md). Driver overhead and bind group metadata are excluded. This cost applies when loading the native console even if only one chat is used. In `GET /api/state`, `native.kv_bytes_per_session` counts just the target and optional draft KV buffers. The broader `native.extra_session_bytes` includes all the components above.

## Radeon checks

Windows, Radeon RX 9070 XT, Qwen4-35B-A3B Q2_K, DFlash 2, 40 GPU routing layers, 143 average expert slots per layer with the profiled layout, adaptive eviction, FP16 prefill, matrix experts, short windows and adaptive verification.

| Follow-up after switching chats | Prompt tokens | Reused | Processed | Output |
| --- | ---: | ---: | ---: | --- |
| A, next eight primes | 85 | 63 | 22 | 23, 29, 31, 37, 41, 43, 47, 53 |
| B, double the previous sum | 64 | 40 | 24 | 84 |

The [GPU test](../../../src/qwen4/session/gpu_tests.rs) compared consecutive turns for each conversation against A1, B1, A2, B2. It repeated this with draft limits (7, 7), (0, 7) and (7, 0). All 12 interleaved responses matched their controls for output IDs, EOS, cache and prefill counts, and proposed and accepted draft counts. With both drafters enabled, all 45 idle buffer fingerprints stayed unchanged in both directions. Cancelling B and rejecting an oversized third request preserved A's prefix.

A separate nine-request HTTP check confirmed that a new ID using an identical transcript got zero cached tokens. B retained 40 tokens across eviction of A. Returning to A processed the full 85 tokens and gave the same answer. Unload reset the extra allocation counter to zero. These checks measure state isolation and prompt work saved. They provide no concurrent throughput measurement.

With both local checkpoints installed and other full-model processes unloaded, run the regression test from the project root.

```powershell
cargo test --release --offline --locked --lib alternating_chat_sessions -- --ignored --nocapture --test-threads=1
```
