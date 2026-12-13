# Qwen4 decode scheduling on the RX 9070 XT

On 13 December 2026 the updated `--short-windows` path raised pooled greedy decode from **76.71 to 85.72 tokens/s** and pooled DFlash 2 decode from **162.52 to 172.68 tokens/s** with 40 GPU routing layers. Most of the gain came from recording consecutive layers in one compute pass. The comparison holds [the earlier expert kernels](amd-expert-decode.md), projections and verifier fixed.

## GPU routing

Median decode tokens/s across four timed rounds. The two time columns give median prefill plus decode plus the last GPU wait, in milliseconds. Each baseline and updated pair ran in the same engine process. Different prompts and drafting modes produce different rates, so compare across each row.

| Prompt | Draft | Previous | Fusion only | Grouping only | Both | Change | Previous time | Updated time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primes | Off | 75.76 | — | — | 84.23 | +11.17% | 502.94 | 469.18 |
| Receiving log | Off | 77.15 | — | — | 86.06 | +11.56% | 2,007.11 | 1,855.72 |
| Primes | DFlash 2 | 193.74 | 194.15 | 202.61 | 204.62 | +5.61% | 295.66 | 288.32 |
| Receiving log | DFlash 2 | 97.69 | 98.40 | 104.02 | 104.54 | +7.00% | 1,706.29 | 1,632.41 |
| JSON squares | DFlash 2 | 257.24 | 258.87 | 269.06 | 270.51 | +5.16% | 959.32 | 922.66 |

All 20 timed comparisons of the updated schedule against the previous one had lower decode time. The four-way DFlash 2 experiment separates the two changes. The limited greedy comparison only measured them together. [DFlash 2 trials](../data/amd-decode-schedule-dflash.csv) · [Greedy trials](../data/amd-decode-schedule-greedy.csv)

## What changed

- [Layer scheduling](../../../src/qwen4/mod.rs) records adjacent directly GPU-routed layers in one wgpu compute pass. The previous schedule opened four passes per layer for the mixer, router, routed experts and shared branch. A full 40-layer run now uses one pass in place of 160. The output head, drafter and state commit remain separate. wgpu still records and submits commands on every step. The implementation does not require CUDA or a vendor graph API.
- [Dispatch fusion](../../../src/qwen4/device.rs) prepares shorter lists using the existing weight bindings. Each layer folds two hyperconnection activations into their projections, applies the shared activation when the up projection finishes and writes the combined experts directly into the four streams. The original rank summation order and four injection gains are preserved. This saves four dispatches per layer, or 160 per complete target step.
- [Fallbacks](../../../src/qwen4/layer.rs) keep the indirect planner when the requested window exceeds a layer's expert capacity. A host route ends a grouped pass. Its final expert wave and shared branch can run together after the CPU provides the assignments. Hybrid CPU experts retain their separate handoff. Prompt processing follows the existing path.

The DFlash 2 log request had 49 target steps. The new counters reported **7,840 dispatches removed** and **7,791 fewer compute passes**. These count different kinds of work and cannot be added together. The native console shows them under **Requests**. Detailed GPU timestamps require separate passes to measure stages, so grouping is disabled during those profiles. Use runs without `--profile` to measure speed.

## CPU and mixed routing

The native console's previous configuration used CPU routing, 64 expert slots per layer on average and the same DFlash 2 settings. Every target step still requires 40 routing readbacks. Its gains were much smaller and more variable.

| Prompt | Timed pairs | Previous tok/s | Updated tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Primes | 4 | 136.61 | 128.16 | −6.18% |
| Primes, independent repeat | 12 | 136.90 | 138.30 | +1.03% |
| Receiving log | 4 | 66.41 | 66.73 | +0.47% |

One short primes pair was 13.5% slower in the first run. The repeat improved 11 of 12 pairs. These samples do not establish a reliable CPU-routing speedup. A separate smoke test with eight GPU-routed layers and 32 host-routed layers crossed a multi-wave boundary and saved 237 passes across four target steps. [First trials](../data/amd-decode-schedule-host.csv) · [Repeat](../data/amd-decode-schedule-host-repeat.csv)

## Correctness and measurement

All 154 requests across the five series matched output token IDs and EOS for their prompt, including warmups and profiles. The answers contained 26, 112 and 191 visible tokens for primes, log and JSON respectively. Within each series, prompt work, expert misses, draft proposals, acceptances and verification widths matched. The isolated Radeon test checks Q8 and BF16 projections, all four gains, shared activations and stream updates bit for bit at widths 1 through 8, including inactive rows.

The full routing runs used Windows, the RX 9070 XT 16 GB, Qwen4-35B-A3B Q2_K on native Rust wgpu/Vulkan, FP16 prompt projections, matrix prompt experts, adaptive eviction and a profiled 5,720-slot pool. DFlash 2 remained loaded with drafting off. Drafted requests used seven proposals, full draft vocabulary and adaptive verification. Prefix reuse was disabled and logical expert residency reset for each request. Round 0 warmed each variant, subsequent timed rounds rotated the order and the final round recorded stage timings.

Rates divide target steps by decode time plus the final GPU wait. Steps count visible tokens plus EOS less the first prediction from prefill. Pooled throughput divides total steps by total elapsed decode time across the timed requests. HTTP, model loading and tokenization are excluded. Results apply to this adapter and these workloads.

## Reproduce

The following full routing setup allocates 12.19 GiB of host-visible banks in addition to the model and device memory. Run with other full models unloaded. Use fresh output paths for each series.

```powershell
cargo test --release --offline --locked --lib decode_fusion_parity -- --ignored
$env:MOE_COMPARE_SCHEDULE = "1"
$env:MOE_COMPARE_DECODE_EXPERTS = "0"
$env:MOE_SHORT_WINDOW_FILE = "artifacts/results/schedule-new.jsonl"
$env:MOE_CASE = "primes,log,json"
$env:MOE_ISOLATE = "1"
$env:MOE_ROUNDS = "4"
$env:MOE_DRAFT = "7"
$env:MOE_MAX_TOKENS = "256"
$env:MOE_GPU_LAYERS = "40"
$env:MOE_SLOTS = "143"
cargo test --release --offline --locked --lib compare_short_windows -- --ignored --nocapture --test-threads=1
python tools/summarize_windows.py $env:MOE_SHORT_WINDOW_FILE --schedule --isolate --cases $env:MOE_CASE --csv artifacts/results/schedule-new.csv
```

For greedy, set `MOE_DRAFT=0`, `MOE_CASE=primes,log` and `MOE_ISOLATE=0`, and omit `--isolate` in the validator. For the CPU-routing series use the same two cases with `MOE_DRAFT=7`, `MOE_GPU_LAYERS=0` and `MOE_SLOTS=64`. The repeat used primes only with `MOE_ROUNDS=12` and `--rounds 12`. For earlier experiments unset `MOE_COMPARE_SCHEDULE`.

This command starts the console with full GPU routing and leaves the model unloaded until you choose to load it.

```powershell
.\target\release\portable-moe.exe console --native --start-unloaded --short-windows --gpu-route-layers 40 --slots 143 --cache-layout profiled --cache-policy adaptive --prefill-kernel f16 --expert-kernel matrix --verify-window adaptive --port 8763
```
