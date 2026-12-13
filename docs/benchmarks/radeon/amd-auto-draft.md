# Automatic DFlash 2 scheduling on AMD

These measurements used CPU expert scheduling for multi-token verification. See the [paired GPU routing measurements](amd-verify-routing.md) for the current implementation.

**Auto is useful when the mix of prompts is unknown.** On this six-prompt test with Qwen4-35B-A3B Q2_K, it retained most of the fixed drafter's gains on structured output and avoided most of its slowdown on free-form writing. Greedy still had the lowest latency on the story and explanation. A fixed seven-token window won on the primes and JSON prompts. The Rust rates were very close.

The [trial CSV](../data/amd-auto-draft-trials.csv) contains every measured run and all warm-ups. In the 18 measured requests per mode, each mode advanced 2,403 decode positions. Summing decode time over those requests gave 37.63 seconds for greedy, 34.03 for fixed seven and 27.90 for Auto. This corresponds to **63.86, 70.62 and 86.13 tokens/s**, respectively. The pooled rate weights long outputs more heavily and depends on these particular prompts.

## Decode rate

Each row uses the median of three warmed runs per mode on the same Radeon RX 9070 XT. Ratios divide the median rates. Auto and fixed seven both verify with the full Q2_K target.

| Workload | Prompt / output tokens | Greedy tok/s | Fixed 7 tok/s | Auto tok/s | Auto vs greedy | Auto vs fixed 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First eight primes | 37 / 26 | 61.21 | 142.76 | 137.28 | 2.24× | 0.96× |
| Receiving log | 614 / 113 | 60.38 | 51.63 | 63.36 | 1.05× | 1.23× |
| Rust common prefix | 53 / 192 | 63.57 | 111.04 | 110.86 | 1.74× | 1.00× |
| Violin maker story | 55 / 188 | 65.88 | 41.03 | 63.00 | 0.96× | 1.54× |
| JSON squares | 57 / 191 | 65.34 | 179.97 | 171.10 | 2.62× | 0.95× |
| Sunset explanation | 49 / 92 | 64.90 | 57.48 | 61.46 | 0.95× | 1.07× |

All three modes matched the same greedy token IDs and stop condition in every run. Rust generation hit its 192-token limit. The other prompts reached end of sequence. Token agreement checks decoding consistency. Answer quality requires separate evaluation. For example, all modes returned the correct 12 squares wrapped in a Markdown code block despite the request for bare JSON.

## Time including prefill

These are medians of prefill plus decode wall time per request. Model loading, tokenization, HTTP and rendering are excluded. Prefill includes the first token prediction. Decode includes subsequent committed tokens and the end-of-sequence decision when present.

| Workload | Greedy ms | Fixed 7 ms | Auto ms |
| --- | ---: | ---: | ---: |
| First eight primes | 632 | 388 | 401 |
| Receiving log | 3174 | 3504 | 3100 |
| Rust common prefix | 3275 | 1987 | 1988 |
| Violin maker story | 3119 | 4850 | 3251 |
| JSON squares | 3201 | 1341 | 1396 |
| Sunset explanation | 1669 | 1852 | 1751 |

## How Auto decides

The [request-local controller](../../../src/qwen4/speculation.rs) has no prompt classifier and retains no performance history between requests.

1. Start with three real single-token greedy steps. Use the median of up to five recent greedy steps as the baseline. Short outputs may finish without a call to DFlash 2.
2. Try up to seven proposals. Divide total time over the most recent eight neural batches by total advances in those batches. A batch earns one advance plus the length of the accepted prefix. A proposed stop token at the first position still incurs proposal cost and a target check.
3. Pause after two batches if cost per advance is at least 150% of the baseline. From three batches onward, pause when the measured saving is 5% or less.
4. Run 32 greedy steps before retrying. A retry must save more than 10% to keep drafting. Subsequent pauses double to 64 and then 128 steps. Eight sustained batches reset the pause length. With fewer than three proposal positions left in the output budget, or insufficient room in the 2,048-token context for the neural block, finish greedily.

The engine keeps the draft KV cache current during greedy steps. A retry can therefore resume without replaying the prompt. Target verification, rejection handling, prefix reuse and cancellation use the [same generation path](../../../src/qwen4/generate.rs) as the fixed modes. The controller measures proposal and target work up to the submission of any state repair, excluding progress callbacks. It adds no GPU synchronization. Some queued repair work can appear in the next step's timing. The per-request decode rate includes the full loop.

The first four cases were used to evaluate and tune the window. A four-batch version paused during a short difficult section of Rust code and delivered a median 88.89 tokens/s. The eight-batch version stayed active there. The JSON and explanation prompts were added after choosing this change. These thresholds are heuristics measured on one adapter.

## Switching behavior

The following counts were stable across the three measured runs. The final column compares target routing waits in fixed seven and Auto. The GPU routes single-token steps directly on this configuration, while multi-token verification still waits per layer. A fallback is a decision to pause. A retry is the next neural attempt after a pause.

| Workload | Greedy steps | Draft batches | Accepted / proposed | Fallbacks | Retries | Routing waits, fixed → Auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First eight primes | 3 | 3 | 20 / 20 | 0 | 0 | 160 → 120 |
| Receiving log | 73 | 11 | 29 / 77 | 2 | 1 | 1800 → 440 |
| Rust common prefix | 3 | 35 | 153 / 241 | 0 | 0 | 1440 → 1400 |
| Violin maker story | 177 | 6 | 5 / 42 | 3 | 2 | 4320 → 240 |
| JSON squares | 3 | 24 | 164 / 168 | 0 | 0 | 960 → 960 |
| Sunset explanation | 88 | 3 | 1 / 21 | 2 | 1 | 1480 → 120 |

In **Chat → Settings → DFlash 2**, select **Auto**. Chat displays the last completed step. Requests shows the counts and recent per-token costs from `native.auto_draft`. These costs include verification for the neural path and are separate from `draft_ms`, which measures proposal calls alone. The latest costs can refer to different parts of the text. Fixed requests omit `auto_draft`. **Off · Greedy** remains the default. The checkbox for adaptive expert caching controls eviction independently.

## Reproduction

Use the [verified checkpoint and prerequisites](amd-dflash.md#run-locally). The native CLI accepts `--draft auto` and loads DFlash 2 automatically. A server started with `console --native --dflash` advertises `native.supports_auto_draft`. Submit `"draft": "auto"` in a model job, or pass the previous integer choices from 0 to 7. In Rust, use `DraftMode::Auto` in the usual draft argument of `Engine::generate` or `Engine::generate_chat` after enabling the drafter.

Unload the console model before benchmarking. Use an unused JSONL path on each run.

```powershell
New-Item -ItemType Directory -Force -Path artifacts/results | Out-Null
$env:MOE_CPU_VERIFY = '1'
$env:MOE_DFLASH_AUTO = '1'
$env:MOE_DFLASH_FILE = 'artifacts/results/auto-reproduction.jsonl'
$env:MOE_GPU_LAYERS = '40'
$env:MOE_CASE = 'primes,log,code,story,json,explain'
$env:MOE_ROUNDS = '3'
cargo test --release --offline --locked --lib compare_neural -- --ignored --nocapture
Remove-Item Env:MOE_DFLASH_FILE, Env:MOE_DFLASH_AUTO, Env:MOE_GPU_LAYERS, Env:MOE_CASE, Env:MOE_ROUNDS, Env:MOE_CPU_VERIFY
```

The [harness](../../../src/qwen4/bench.rs) loads both checkpoints once on Windows with wgpu/Vulkan. It uses a single conversation, 64 expert slots per layer, adaptive cache eviction, FP16 tiled prefill where eligible, 40 GPU routing layers, and no profiling or prompt reuse. Logical expert residency resets before each request. Round zero warms all modes. The first mode rotates across rounds one through three. Compare modes within the same run because clock speed, driver activity and memory pressure affect absolute throughput.
