# Automatic expert cache sizing on the Radeon RX 9070 XT

**Use `--slots auto` with the default 1,024 MiB reserve on this machine.** On 13 December 2026 the native Windows Vulkan engine selected 5,760 expert slots, up from the fixed 2,560. On the 614-token receiving log this raised median greedy decode by **7.6%** and DFlash 2 decode by **12.1%**. With DFlash, median decode weight transfers fell **73.2%**, from 9,555 to 2,564 MiB. Model time for the same answer fell from 2.332 to 2.097 seconds.

All **48 timed requests and 16 warm-ups** passed both factual checks and the exact token and stop checks against the first greedy result for each prompt. This is a paired correctness check on two tasks. It does not establish equivalence on arbitrary prompts.

## Measured results

Rates are median tokens per second across three timed requests. The log time includes both prefill and decode. Uploads and hit rate cover log decode only.

| GPU slots | Draft | Prime decode | Log prefill | Log decode | Log seconds | Uploads (MiB) | Hit rate |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,560 | Off | 72.58 | 624.58 | 70.34 | 2.580 | 7,144 | 83.64% |
| 4,480 | Off | 78.75 | 660.42 | 74.65 | 2.432 | 3,258 | 92.54% |
| 5,760 | Off | 77.75 | 685.82 | 75.66 | 2.397 | 2,126 | 95.13% |
| 6,160 | Off | 78.80 | 691.07 | 76.77 | 2.346 | 1,753 | 95.99% |
| 2,560 | DFlash 2 | 175.11 | 617.67 | 83.73 | 2.332 | 9,555 | 87.17% |
| 4,480 | DFlash 2 | 214.82 | 653.85 | 91.89 | 2.158 | 4,028 | 94.59% |
| 5,760 | DFlash 2 | 217.47 | 679.33 | 93.90 | 2.097 | 2,564 | 96.56% |
| 6,160 | DFlash 2 | 217.77 | 685.74 | 94.97 | 2.074 | 2,138 | 97.13% |

## Capacity and tradeoffs

| Requested | Reserve (MiB) | Initial slots | Retries | Final slots | Expert pool (GiB) | Estimated headroom at load (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 per layer | — | 2,560 | 0 | 2,560 | 3.05 | 7,953 |
| 112 per layer | — | 4,480 | 0 | 4,480 | 5.33 | 5,661 |
| Auto | 1,024 | 8,160 | 6 | 5,760 | 6.86 | 4,101 |
| Auto | 512 | 8,600 | 7 | 6,160 | 7.33 | 676 |

The last 400 slots cost 487.5 MiB. They added 1.1% to DFlash log decode and 0.1% to DFlash prime decode. This small difference is within the range where run variation can matter. The driver budget also changed during loading. In the 512 MiB trial it went from 15,417 to 12,481 MiB. The headroom column is a snapshot and can change independently of the requested cache size. We stopped at the capacity the checks allowed.

On the [earlier Strata comparison](amd-strata.md), Strata HIP with 6,669 slots reached 90.20 greedy log decode and 1,510.80 log prefill. Even at 6,160 slots, our greedy engine still trails those measurements, especially for prefill. The larger cache reduced expert transfers substantially, but the timings leave room to improve prompt computation and scheduling. The runners have different precision, generated lengths and memory layouts. A DFlash versus greedy comparison cannot isolate backend speed.

## What the numbers measure

The [trial CSV](../data/amd-cache-budget-trials.csv) includes the first request in each group as round zero. The medians above exclude those warm-ups. All four processes used the same release build, Qwen4-35B-A3B Q2_K GGUF shards, a 2,048-token context, all 40 GPU routing banks, adaptive eviction, the profiled layout, automatic prompt routing, FP16 dense prefill and matrix prompt experts. The RadixArk drafter stayed loaded for greedy runs. The speculative runs used up to seven guesses, the full vocabulary and adaptive verification.

Each process ran the same two tasks in the same order, greedy first and then DFlash 2. The prime list had 37 input and 26 output tokens. The receiving log had 614 input and 112 output tokens. Prompt reuse was disabled and the runner checked that each request reported zero cached prompt tokens. **Expert weights stay warm between requests.** Repeating an identical task favors a large expert cache, particularly on the short prime list. These results do not predict throughput on unrelated prompts or multiple users. Three timed repetitions per case give a useful direction but limited precision.

Decode counts generated positions after the first token, including a stop decision. Engine time adds prompt and generation time and excludes model loading, HTTP polling and rendering. The transfer column counts 1,277,952 bytes per decode expert fill, including speculative verification. It measures requested expert weight payload. Actual bus traffic can differ.

## Memory policy

* The native engine creates the dense, recurrent, KV, scratch, optional DFlash and GPU routing buffers before measuring. The 40 host-visible banks contain 12.19 GiB of packed expert weights. These are separate from the device-local expert pools.
* The Vulkan query uses the selected adapter's largest device-local heap. On Windows the engine also reads dedicated usage across processes using the same adapter's LUID. It takes the smaller of the remaining driver budget and the physical headroom. The two usage counts overlap, so subtracting both from the same total would double-count the model.
* After the requested reserve and 128 MiB of planning margin, the planner rounds down to whole slots per layer on average. Each step costs 48.75 MiB across 40 layers. Each binding must fit the device limit. The benchmark used the original interpolation from 64 slots to full residency. The [current profile](amd-large-cache.md) adds a calibration point at 143 while preserving the exact total.
* The loader clears the actual candidate buffers, waits for the queue and rechecks memory. It charges at least the pool size against the initial headroom even if a system counter lags. If the reserve is breached or a pool allocation fails, it releases the trial buffers and retries with a smaller pool. The minimum is 64 slots per layer on average. An unavailable required measurement or insufficient space at that floor returns a load error.
* Sizing runs only at model load. Eviction runs during inference. The estimate cannot prevent another process from consuming VRAM afterwards. Reload to resize the cache. A fixed numeric slot count bypasses automatic sizing and keeps the requested capacity.

## Reproduce

Run from the project root with the local GGUF and DFlash weights installed. Unload other models and use a new output directory. The runner launches and closes a separate loopback console for each setting, stores JSONL with per-request token IDs and memory snapshots, and produces a CSV. Actual slot counts depend on the current desktop and driver budget.

```powershell
cargo build --release --locked
pnpm --dir web build
python tools/bench_cache.py --reserve 1024 512 --output artifacts/results/my-cache-sweep
```

To test the retry logic separately on an idle GPU, the following test allocates real expert buffers and simulates a drop in remaining headroom after the first allocation. It checks that all 40 replacement pools fit the smaller profile.

```powershell
cargo test --locked --lib retry_replaces_all_trial_pools -- --ignored
```
