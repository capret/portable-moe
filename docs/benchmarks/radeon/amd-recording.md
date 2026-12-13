# Qwen4 command recording on the RX 9070 XT

On 13 December 2026, preparing wgpu commands during GPU execution improved pooled greedy decode by **7.18%** and DFlash 2 decode by **3.25%**. The control used the [previous grouped schedule](amd-decode-schedule.md), including the same fused shaders. Both configurations ran in the native Rust engine on Windows with Vulkan and Qwen4-35B-A3B Q2_K.

## Performance

Each rate is the median of six timed runs in tokens/s. Wall time measures the entire generation call, including tokenization, prefill, command buffer cleanup and a final wait for GPU completion. It excludes model loading and HTTP. The final column counts target steps that used a buffer prepared during an earlier step of that request.

| Prompt | Draft | Previous | Advance recording | Change | Previous wall (ms) | New wall (ms) | Ready / steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primes | Off | 84.33 | 89.85 | +6.54% | 469.25 | 449.75 | 25 / 26 |
| Receiving log | Off | 86.02 | 92.06 | +7.02% | 1,854.39 | 1,769.05 | 111 / 112 |
| Primes | DFlash 2 | 204.54 | 206.27 | +0.84% | 288.31 | 288.66 | 2 / 4 |
| Receiving log | DFlash 2 | 104.39 | 108.56 | +4.00% | 1,637.14 | 1,594.58 | 46 / 49 |
| JSON squares | DFlash 2 | 271.01 | 276.93 | +2.19% | 922.26 | 906.72 | 22 / 24 |

All 30 timed pairs had faster decode after the final wait. Total time for the short DFlash 2 primes request was essentially unchanged. Across these prompts, pooled greedy throughput went from 85.51 to 91.65 tokens/s and pooled DFlash 2 throughput from 172.45 to 178.05 tokens/s. These rates divide total generated steps by the sum of decode and final wait times. Steps include EOS and exclude the first prediction produced in prefill. [Greedy trials](../data/amd-recording-greedy.csv) · [DFlash 2 trials](../data/amd-recording-dflash.csv)

## How it works

The [request-local recorder](../../../src/qwen4/recording.rs) submits the current target step, then uses the interval before waiting for the result to record a fresh command buffer of the same width. wgpu consumes a buffer on submission. The engine still records commands every step. Only the first occurrence of each width needs to do that work immediately before submission.

The engine holds at most eight unsubmitted buffers. It queues current embeddings, positions and expert routing maps before submitting each buffer. Recording never advances model state. Unused buffers drop on completion, error or cancellation. The caller may then change routing, cache bindings or drafting settings. Mixed CPU/GPU routing, multi-wave widths and detailed GPU timestamps keep the previous path.

The Requests inspector displays `recorded_ahead`, `prepared_buffers` and `prepare_ms`. Preparation time includes buffers left unused and overlaps GPU work. For example, the greedy receiving log spent a median 87.83 ms preparing buffers and finished about 85 ms sooner. Preparation time should not be added to decode time or treated as a direct measurement of time saved.

## Separate test of recurrent updates

In a [second DFlash 2 comparison](../data/amd-recording-inline.csv), both variants used advance recording. The experimental shader calculated the accepted prefix and submitted the journal update together with verification. The CPU independently verified the prefix length on all 490 such commits, including warmups. Each commit removed one separate queue submission.

| Prompt | Separate update (tok/s) | Combined update (tok/s) |
| --- | ---: | ---: |
| Primes | 207.13 | 207.04 |
| Receiving log | 108.36 | 108.37 |
| JSON squares | 276.65 | 276.79 |

The changes were below 0.1% on every prompt. The release keeps separate recurrent updates. The alternate shader remains available for test builds.

## Correctness and reproduction

All 128 requests across the three series matched token IDs and EOS for their respective prompts. Each pair also matched verification widths, proposal and acceptance counts, and cache misses. One warmup and one GPU timestamp run per variant are excluded from the timing comparison. The benchmark alternated execution order, reset logical cache residency and disabled prompt reuse. It used FP16 prompt projections, matrix prompt experts, adaptive eviction, profiled capacity, 40 GPU routing layers and 143 slots per layer on average. DFlash 2 stayed loaded for both modes. Drafted runs used seven proposals, full vocabulary and adaptive verification.

The separate `recorded_chat_boundaries` test uses 64 slots per layer on average. It cancels a request with work prepared, switches to DFlash 2, reuses a chat prefix across two verification widths, exercises multi-wave routing and then drops one GPU bank. A fresh greedy continuation must match the cached answer.

The 40 banks allocate 12.19 GiB of host-visible memory in addition to the weight cache. Run one full model at a time. This command launches the local console with the model initially unloaded.

```powershell
.\target\release\portable-moe.exe console --native --start-unloaded --short-windows --gpu-route-layers 40 --slots 143 --cache-layout profiled --cache-policy adaptive --prefill-kernel f16 --expert-kernel matrix --verify-window adaptive --port 8763
```

Use a fresh output path for each benchmark series.

```powershell
cargo test --release --offline --locked --lib recorded_chat_boundaries -- --ignored
$env:MOE_COMPARE_RECORDING = "1"
$env:MOE_COMPARE_INLINE = "0"
$env:MOE_COMPARE_SCHEDULE = "0"
$env:MOE_COMPARE_DECODE_EXPERTS = "0"
$env:MOE_ISOLATE = "0"
$env:MOE_SHORT_WINDOW_FILE = "artifacts/results/recording-new.jsonl"
$env:MOE_CASE = "primes,log,json"
$env:MOE_DRAFT = "7"
$env:MOE_ROUNDS = "6"
$env:MOE_MAX_TOKENS = "256"
$env:MOE_GPU_LAYERS = "40"
$env:MOE_SLOTS = "143"
cargo test --release --offline --locked --lib compare_short_windows -- --ignored --nocapture --test-threads=1
python tools/summarize_windows.py $env:MOE_SHORT_WINDOW_FILE --recording --rounds 6 --cases $env:MOE_CASE
```

For greedy use `MOE_DRAFT=0` and `MOE_CASE=primes,log`. For the separate recurrent update comparison use the DFlash 2 settings above with `MOE_COMPARE_INLINE=1`. Clear both new comparison flags before running earlier benchmarks.
