# GPU expert routing for Qwen4 verification on AMD

These measurements used CPU scheduling for multi-token prefill. See the [prompt routing comparison](amd-prompt-routing.md) for the new prefill policy.

On a Radeon RX 9070 XT, moving multi-token expert selection and slot assignment to WGSL improved pooled decode throughput by **8.7% for fixed seven-token DFlash 2** and **3.7% for Auto**. All 120 generations, including warm-ups, matched greedy output token IDs and stopping behavior. This comparison isolates the routing change within the native Rust engine. It does not measure Basalt or llama.cpp.

## Decode throughput

The CPU and GPU columns describe **who schedules experts during multi-token verification**. Both configurations run the target and neural draft model on the same Radeon and use GPU routing for single-token steps across all 40 layers. Greedy uses only those single-token steps after prefill.

| Workload | Prompt / output tokens | Greedy | Fixed 7 CPU | Fixed 7 GPU | Gain | Auto CPU | Auto GPU | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First eight primes | 37 / 26 | 62.99 | 142.03 | 155.79 | 9.7% | 139.65 | 148.84 | 6.6% |
| Receiving log | 614 / 113 | 60.60 | 51.47 | 56.50 | 9.8% | 63.29 | 64.27 | 1.6% |
| Rust common prefix | 53 / 192 | 63.38 | 110.15 | 120.56 | 9.4% | 110.11 | 119.85 | 8.8% |
| Violin maker story | 55 / 188 | 65.58 | 41.12 | 44.23 | 7.6% | 63.00 | 63.41 | 0.7% |
| JSON squares | 57 / 191 | 63.39 | 175.37 | 192.28 | 9.6% | 168.71 | 184.83 | 9.6% |
| Sunset explanation | 49 / 92 | 65.25 | 57.08 | 62.09 | 8.8% | 61.16 | 61.63 | 0.8% |
| **Pooled tok/s** | | **63.53** | **70.29** | **76.41** | **8.7%** | **85.64** | **88.83** | **3.7%** |

Each workload shows median decode tokens per second over three measured runs. The pooled row divides 2,403 committed decode advances per mode by total decode time across 18 requests. Prefill supplies the first output. Decode counts the subsequent output tokens and the stop decision when reached. More speculative rows do not inflate the rate. The Rust prompt reached its 192-token cap. The others ended with EOS.

Choose Auto for this mix of prompts. Fixed seven was fastest for primes, Rust and JSON. Greedy still won on both prose prompts. Drafting can waste work when the target rejects many proposals. Treat the small Auto changes on prose as inconclusive with three repetitions. The pooled gain depends on the prompt mix.

## Time including prefill

Median milliseconds per request, measured after tokenization. Includes drafting, target verification, readback and state repair. Excludes loading, HTTP and rendering.

| Workload | Greedy | Fixed 7 CPU | Fixed 7 GPU | Auto CPU | Auto GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| First eight primes | 621 | 390 | 373 | 395 | 387 |
| Receiving log | 3166 | 3522 | 3326 | 3101 | 3076 |
| Rust common prefix | 3279 | 1996 | 1850 | 2002 | 1860 |
| Violin maker story | 3134 | 4840 | 4517 | 3250 | 3228 |
| JSON squares | 3291 | 1368 | 1274 | 1408 | 1313 |
| Sunset explanation | 1661 | 1863 | 1735 | 1756 | 1745 |

## Target decode counters

Totals exclude warm-ups and prefill. These counters cover the target graph. The drafter also performs its own transfers.

| Mode | Time (s) | Routing readbacks | Result readbacks | Readback MiB | Expert fills | Accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 37.83 | 0 | 2,403 | 2.94 | 85,572 | — |
| Fixed 7 CPU | 34.19 | 30,480 | 765 | 229.83 | 139,227 | 1,638 / 5,121 |
| Fixed 7 GPU | 31.45 | 0 | 765 | 7.21 | 139,227 | 1,638 / 5,121 |
| Auto CPU | 28.06 | 9,840 | 1,287 | 77.57 | 96,930 | 1,116 / 1,707 |
| Auto GPU | 27.05 | 0 | 1,279 | 3.72 | 98,536 | 1,124 / 1,763 |

Fixed seven performs identical work in both runs. The [benchmark](../../../src/qwen4/bench.rs) checks proposal counts, repairs, decode misses and the final cache contents, usage, eviction scores and latest expert choices for every layer. The 762 multi-token windows each avoided 40 target routing readbacks. All 765 target batches still needed one output readback each. Auto chooses when to draft based on observed time, so its counts can change as verification gets faster.

## How routing works

1. Rust builds an inverse cache map and orders up to eight eviction candidates per row for each enabled layer. It accounts for adaptive score decay over the window. Any resident expert gaining heat during the window is protected from eviction.
2. [WGSL](../../../src/qwen4/kernels/route.wgsl) ranks the 256 router logits independently for each row. One workgroup then protects all resident hits across the window and assigns slots to unique missing experts in first-use order. Repeated experts share one packed weight copy.
3. The GPU runs the expert kernels. The prediction readback includes eight packed ID and slot pairs per row per enabled layer. [Rust](../../../src/qwen4/routing.rs) checks the assignments against its own cache and updates residency statistics. A mismatch invalidates the affected cache state.

The path runs automatically with GPU routing enabled, GPU token selection and a prediction for each row. It serves both DFlash 2 and prompt lookup. A window of two to eight rows requires at least eight cache slots per row on the layer. The default 64 slots support all eight rows. The engine uses the CPU scheduler for oversized windows, replay without predictions and layers outside the configured range. This benchmark keeps multi-token prompt scheduling on the CPU for reproducibility.

The CLI defaults to zero GPU routing layers. All 40 layers need 12.19 GiB of host-visible packed expert buffers in addition to the hot cache and other weights. Verification reuses the banks already loaded for single-token routing. The device must support mappable primary buffers and 312 MiB storage bindings. Only the Radeon configuration below was measured.

## Reproduce

Windows, RX 9070 XT, Vulkan via wgpu, native Qwen4-35B-A3B Q2_K and the RadixArk DFlash 2 checkpoint on the same machine. The [setup instructions](../../guides/native.md) describe the files. Unload any running model for an isolated comparison. Use a fresh output path each time.

```powershell
New-Item -ItemType Directory -Force -Path artifacts/results | Out-Null
$env:MOE_GPU_LAYERS = '40'
$env:MOE_COMPARE_VERIFY = '1'
$env:MOE_DFLASH_AUTO = '1'
$env:MOE_CASE = 'primes,log,code,story,json,explain'
$env:MOE_ROUNDS = '3'
$env:MOE_DFLASH_FILE = 'artifacts/results/verify-reproduction.jsonl'
cargo test --release --locked --offline --lib compare_neural -- --ignored --nocapture
Remove-Item Env:MOE_GPU_LAYERS, Env:MOE_COMPARE_VERIFY, Env:MOE_DFLASH_AUTO, Env:MOE_CASE, Env:MOE_ROUNDS, Env:MOE_DFLASH_FILE
```

The harness keeps the drafter loaded, uses adaptive residency and the FP16 tiled prefill option, resets expert residency for every request and disables profiling and prompt reuse. Round zero warms every mode. The measured order reverses between rounds. See [all 120 trials](../data/amd-verify-routing-trials.csv). The benchmark options above affect only the test harness. Set `MOE_CPU_VERIFY=1` without `MOE_COMPARE_VERIFY` to reproduce the earlier multi-token schedule.

The [shader parity test](../../../src/qwen4/routing.rs) exercises LRU and adaptive policies with 16, 31, 64, 89 and 256 slots. It checks ties, repeated choices, later resident hits, probabilities, nonfinite input and packed weight bits. The [mixed routing test](../../../src/qwen4/mod.rs) compares three enabled layers and 16 slots with CPU scheduling, including fallback and prompt lookup replay.

```powershell
cargo test --release --locked --offline --lib gpu_window_matches_cpu_cache_and_weights -- --ignored
cargo test --release --locked --offline --lib verify_mixed_routing_windows -- --ignored
```

To inspect a request, enable **Profile stages** under **Chat → Settings**, choose **DFlash 2 → Auto** and open **Requests → Profile** afterward. Compare the prefill and decode routing waits separately. The API fields `gpu_verify_batches`, `gpu_verify_rows` and `decode_route_readbacks` are available even with profiling off. A window counts once when one or more layers use GPU routing.
