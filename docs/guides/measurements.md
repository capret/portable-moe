# Reproducing earlier engine comparisons

[Documentation](../README.md) / [Project](../../README.md)

## Paired measurements on the Radeon RX 9070 XT

These earlier batching results predate the attention and recurrent changes. Use `MOE_REFERENCE_MIXERS=1` with `compare_variants` to select the previous shaders.

Median tokens/s across three warm runs per workload on Windows. The eight-token control uses the original batch size, separate weight copies, one-token projections and CPU selection in the current scheduler. The optimized path groups experts, uses tiled projection, GPU selection, a wider prompt batch and reusable transfers. Neither path used drafting, profiling or prompt reuse. The benchmark alternates order and resets logical expert residency before every timed request. Both native paths produced identical output IDs in all trials.

| Workload | Engine | Prefill | Decode |
| --- | --- | ---: | ---: |
| Eight primes, 37 prompt tokens | Native control | 30.2 | 43.4 |
| Eight primes | Native optimized | 112.8 | 43.8 |
| Eight primes | llama.cpp Vulkan | 109.5 | 29.5 |
| Receiving log, 614 prompt tokens | Native control | 44.5 | 30.7 |
| Receiving log | Native optimized | 280.0 | 32.0 |
| Receiving log | llama.cpp Vulkan | 539.6 | 28.3 |

The long prompt took 13.81 s to prefill on the control and 2.19 s on the optimized path. A separate profiling run found 40 routing waits instead of 3,080 and 9.02 GB of prompt expert uploads instead of 42.64 GB. The native engine generated 110 visible tokens on the log. llama.cpp reported 140 predicted tokens and a different continuation. Both found 119 grams. The reference used automatic Vulkan placement and a 4,096-token context. The native context was 2,048. Timing conventions and placement vary, so these results only describe the recorded workloads. Native trials · Reference trials

To reproduce the comparison, unload other models and use fresh file names. The native benchmark warms each workload once before timing and writes one JSON record per trial. To isolate stages, set `MOE_VARIANTS` to `baseline,grouped,tiled,gpu_selection,wide,optimized` for cumulative changes. The grouped variant uses 192-token batches. The wide variant uses the device limit. Set `MOE_PROFILE` to `1` for diagnostics.

```powershell
$env:MOE_BENCH_FILE = "artifacts/native-trials.jsonl"
$env:MOE_ROUNDS = "3"
$env:MOE_MAX_TOKENS = "256"
$env:MOE_PROFILE = "0"
cargo test --release --locked --lib compare_variants -- --ignored --nocapture
Remove-Item Env:MOE_BENCH_FILE, Env:MOE_ROUNDS, Env:MOE_MAX_TOKENS, Env:MOE_PROFILE
# After the native run exits, start the reference server and wait for Ready.
python tools/bench_reference.py --output artifacts/reference-trials.jsonl
```

## Earlier measurements before batching improvements

Both engines returned 42 for the arithmetic check and 119 grams for bin 17. These are single runs of the same 614-token receiving log, with different generated continuations. They are functional checks and indicative timings. The native prefill timer includes prediction of the first token. Decode throughput counts subsequent prediction steps including the end token, while the displayed answer length excludes it.

| Engine | Prompt tokens/s | Decode tokens/s | Output tokens |
| --- | ---: | ---: | ---: |
| Native wgpu, 64 slots per layer | 29.0 | 17.8 | 110 |
| llama.cpp Vulkan, automatic placement | 699.8 | 37.0 | 140 |

In an earlier build that replayed rejected blocks, the eight-prime test with greedy decoding produced 26 answer tokens at 30.5 tokens/s. Three-token prompt lookup produced identical IDs at 21.7 tokens/s. Ten of 25 guesses were accepted. The eight replays made speculation slower in this trial. Both tests started new native processes, so the expert caches started empty. OS file caching and other GPU activity can affect results.

## Comparing with Strata and llama.cpp

The [three-engine benchmark](../benchmarks/radeon/amd-strata.md) runs the same Qwen4 prime list and receiving log against the native console, llama.cpp or Strata. It reports prompt and decode rates, output counts and engine time, checks answers and rejects cached prompts. Use one server at a time. Strata HIP ran on the RX 9070 XT using the same Q2_K source shards. It reached 90.2 decode tokens/s on the receiving log with 6,669 GPU expert slots and 72.2 with 2,560. The native engine ran at 70.64 with greedy decoding and 83.75 with DFlash 2 using 2,560 slots. The guide also includes [Radeon tests of a Strata-inspired WGSL optimization](../benchmarks/radeon/amd-strata.md#what-we-tested-from-strata).

## Optional llama.cpp baseline

The reference path connects to a separate local llama.cpp server. On the RX 9070 XT the reference setup uses the Q2_K GGUF, one slot, a 4,096-token context, and automatic Vulkan/host placement. For a fresh setup on Windows, expand the Windows Vulkan x64 archive under `artifacts/llama-b13171/`, then download the three matching GGUF shards into one directory. The first shard is the entry point for all three. Existing downloads in those directories can be reused. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) · [GGUF weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11)

```powershell
.\tools\start_qwen_server.ps1
```

With the model server running, this end-to-end smoke test checks a deterministic arithmetic answer and records token counts, prefill speed and decode speed on a longer prompt. It writes the original server timings and generated text to the report.

```powershell
python tools/smoke_qwen.py --output artifacts/results/qwen4-smoke.json
```

On the Windows RX 9070 XT with llama.cpp b13171, the warmed Q2_K server read a 614-token prompt at 699.8 tokens/s and generated 140 tokens at 37.0 tokens/s in one request. The server reported zero cached prompt tokens. It returned 42 for the arithmetic check and retrieved the expected 119 grams from the 32-row log. These rates describe one slot and the test above. Local generation report
