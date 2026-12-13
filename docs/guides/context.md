# Native Qwen4 context sizing

Context is the total number of tokens available to one conversation. It includes the template, system messages, chat history, new prompt and reserved answer. The default stays at 8,192 tokens to preserve existing launches. There is no 32K preset or GPU-name check in the planner.

## Choose a size

In the native console, open **Load model** and choose **Automatic** or **Fixed size**. The setting applies to all resident chats. Changing it requires unloading the engine, which clears GPU prefix state. The browser can send the previous messages again. By default each chat owns a separate context. With [continuous batching](continuous.md) all chats share one context budget. Each reservation rounds up to a 64-token page. A single request can still use the whole context.

The same choice is available at startup. Run one command at a time.

```powershell
cargo run --release --locked -- console --native --context auto --kv-cache f16 --start-unloaded
cargo run --release --locked -- native --context 16384 --kv-cache f16 --tokens 32 --prompt "What is 17 + 25?"
```

- **Fixed** accepts an integer token count of at least 64. For example, 33,011 tokens require 33,024 rows of storage. The extra rows are padding. A request for 33,012 tokens still fails. Use this mode when comparing different machines on the same workload.
- **Automatic** picks a context when loading the model. The result may vary with GPU use. The CLI has one resident conversation and the console has two. Automatic sizing can choose different limits for those processes on the same adapter.
- The console still caps a single reply at 4,096 tokens. The tokenizer accepts at most eight UTF-8 bytes per configured token for each message. The native HTTP request limit for a loaded engine is the larger of 128 KiB and 16 bytes per configured token. The actual admission decision uses the tokenized prompt and requested answer.

## Memory and device limits

The [planner](../../src/qwen4/context.rs) reads `qwen4exp.context_length` from the GGUF. The local Q2_K shards declare 1,048,576 tokens. That value describes the checkpoint. Each attention layer uses one storage binding by default. With [host KV](host-kv.md), the layer can use separate GPU and host-visible bindings. Each tier must fit its binding and the engine must fit all resident state into memory. Check the reported `tokens` for the active context.

| Per chat or shared pool | FP32 KV | FP16 KV | INT8 KV |
| --- | ---: | ---: | ---: |
| Target KV per allocated token, ten attention layers including scales | 40 KiB | 20 KiB | 10.625 KiB |
| Sparse indexer per allocated token | 6.25 KiB | 6.25 KiB | 6.25 KiB |
| Additional target and indexer state per 1,024 tokens | 46.25 MiB | 26.25 MiB | 16.875 MiB |
| Optional DFlash rings per chat, fixed size | 20.08 MiB | 10.04 MiB | 10.04 MiB |

Choose **KV cache precision** when loading the native engine or set `--kv-cache f32`, `f16` or `int8`. [INT8 storage](../benchmarks/radeon/amd-int8-kv.md) gives about 1.56 times as many pages as FP16 for the same target and index budget. The actual context can grow less if the binding size, scratch, model ceiling or available memory limits it.

The recurrent and rollback buffers have a fixed cost. Model weights, temporary workspace and expert pools are shared between chats. Sequential mode reserves whole buffers at load time. Continuous mode allocates attention pages as the shared pool grows, retains private recurrent state per slot and can evict idle prefixes. Its planner includes an extra attention layer during a resize.

1. Read the smaller of the adapter’s maximum buffer and storage binding sizes. Calculate how many 64-token pages fit per binding, including the sparse indexer. Add the host allowance up to a second binding when enabled. Enforce both this ceiling and the model limit.
2. Estimate the shared weights, recurrent state, optional draft model, minimum expert pools and workspace. Host-visible routing banks count toward the estimate on devices that do not report a discrete GPU. The estimate conservatively includes the draft file’s CPU codebooks.
3. For automatic context with memory telemetry, deduct that estimate, the VRAM reserve (default 1,024 MiB) and 128 MiB of padding. Budget up to half of the remainder for attention state across all chats and extra long-context workspace. The other half leaves room for expert residency and allocator overhead. This is a sizing heuristic. Other GPU programs and driver allocations can change the actual headroom.
4. Without a memory reading, automatic context uses up to 8,192 tokens, bounded by the model and storage binding. Fixed sizing still works without telemetry. With a reading, either mode can reject a plan whose estimated payload exceeds available memory.
5. With `--max-running auto`, use the chosen context to check how many private states fit, from one through eight. The planner protects the reserve when adding slots. Without memory telemetry the scheduler uses a single paged slot.
6. If `--slots auto` is also requested, [expert sizing](../../src/qwen4/budget.rs) runs after the model and chat buffers have been allocated. It has separate telemetry requirements. Use fixed expert slots on adapters without the required counters. Smaller uniform caches and fewer GPU routing layers can help on constrained hardware.

The [sparse selector](../../src/qwen4/kernels/qsa.wgsl) moves large pool lists to shared scratch beyond the logits when they would overlap expert jobs. It uses 32-bit counts for ties and bounds per-thread temporary storage. The [DFlash shortlist](../../src/qwen4/draft_vocab.rs) grows up to the vocabulary size, while its sliding attention window stays fixed.

For [wide verification](continuous.md#wider-verification) the planner accounts for up to 16 rows of target logits in shared scratch. The binding must also hold the matching activation rows, page tables and any extended sparse attention scores. On a smaller binding the planner reduces the prefill ceiling or keeps the eight-row verification limit. This is independent of the logical context limit and the number of draft guesses per chat.

## API and diagnostics

- Rust callers set `LoadOptions.context` to `ContextSize::Auto` or `ContextSize::Fixed(n)`. Read `Engine::context_plan()` and `Engine::kv_bytes_per_session()` after loading.
- To choose a size on a stopped native console, send `{"load":true,"context":"auto"}` or `{"load":true,"context":33011}` to `POST /api/model`. Omitting the field reuses the previous choice. The server rejects a change while the model is loading or running.
- The native CLI prints `context_plan`. The console exposes `native.context_plan` in `GET /api/state`. Compare `tokens` with the allocated `rows`, `model_limit` and per-binding `binding_limit`. Both limits are theoretical ceilings. The active `native.context_length` is null while an automatically sized engine is unloaded.
- `attention_bytes` covers the total capacity for target KV and indexer state. In continuous mode the actual live allocation is `native.pool.backed_bytes`. `kv_bytes_per_session` covers one chat’s target and optional draft KV. These counters overlap and should not be added.

## Verification

These Windows trials used Qwen4-35B-A3B Q2_K on the RX 9070 XT, two FP16 KV chats, DFlash, profiled expert slots, adaptive eviction, 40 routing banks, short windows, FP16 projection prefill, matrix experts and adaptive verification. Each row is one full-budget retrieval trial with no prefix reuse. Eight output tokens were reserved. All three retrieved `583`. The fixed trial rejected a request for nine output tokens on the same prompt.

| Mode | Average expert slots per layer | DFlash vocabulary | Tokens per chat | Prompt tokens | Prefill time |
| --- | ---: | --- | ---: | ---: | ---: |
| Fixed | 96 | Full | 33,011 | 33,003 | 25.70 s |
| Automatic | 110 | Reduced | 43,008 | 43,000 | 33.93 s |
| Automatic | 143 | Full | 27,328 | 27,320 | 21.05 s |

The automatic trials had about 14.5 GiB available before load. Both used the same sizing rule. More expert slots leave less space for context. The draft vocabulary affects generation and does not enter the sizing formula. Timings here describe different prompt lengths and are unsuitable for judging which cache configuration is faster. These single-code retrieval prompts provide limited evidence about long-document quality.

To repeat the prompt on an idle, loaded native console, replace the URL with your port. The 45-token overhead is specific to this checkpoint and chat template. Look up the returned request ID under **Requests** and check the processed token count and answer.

```powershell
$base = "http://127.0.0.1:8763/api"
$limit = (Invoke-RestMethod "$base/state").native.context_length
$prompt = "The locker code is 583. Ignore the following filler words." + (" test" * ($limit - 8 - 45)) + [char]10 + "Return only the locker code."
$job = @{ mode = "model"; prompt = $prompt; max_tokens = 8; draft = 7; cache_prompt = $false }
Invoke-RestMethod "$base/runs" -Method Post -ContentType "application/json" -Body ($job | ConvertTo-Json -Compress)
```

The GPU reference compares attention and pool selection at 33,011 tokens with a CPU calculation. A separate synthetic selector test uses 270,336 positions and over 65,535 tied pools. The latter uses only scratch space. Simulated adapter limits cover the no-telemetry fallback, low memory, varying binding sizes, multiple sessions and a large device reaching the model limit. Only the RX 9070 XT has been hardware-tested in these runs.

```powershell
cargo test --offline --locked --lib qwen4::context
cargo test --offline --locked --bin portable-moe context_selection
cargo test --release --offline --locked --lib -- --ignored --nocapture --test-threads=1 qsa_tests gpu_draft_candidates reduced_draft_head_matches_full_projection
```
