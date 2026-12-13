# GPU prompt routing on the RX 9070 XT

This report covers standard experts. The newer [grouped GPU planner](amd-matrix-routing.md) also routes long chunks automatically when matrix experts and all 40 packed banks are enabled.

**Use `--prefill-routing auto` with GPU routing layers enabled.** With a 64-slot cache, automatic dispatch uses the GPU planner on 9–63 token prompt chunks. It preserves the existing CPU schedule on larger chunks because small numerical differences can change the generated answer. The `cpu` setting keeps the original multi-token prompt path. The `gpu` setting opts into the longer experimental path. Single-token routing and DFlash 2 verification have independent policies.

## What changed on this machine

On the 37-, 53- and 55-token prompts, the GPU path reduced combined prefill time from 3.942 to 3.685 seconds over 18 measured requests per mode. The reduction was **8.2% on cold expert caches and 4.3% on warm ones**, or 6.5% for this equal mix. The [trial data](../data/amd-prompt-routing-trials.csv) includes warm-ups. All 24 GPU runs for these prompts matched their CPU-scheduled counterparts in token IDs and stopping condition. Counts of expert fills also matched.

The table compares forced CPU and GPU prompt scheduling. Times are median milliseconds from the start of prompt evaluation to the first prediction, with three measured runs per cell. Tokenization, model loading, HTTP, rendering and subsequent decoding are excluded. Savings use the unrounded medians. Timing variation matters for small differences.

| Prompt | Tokens | Cold CPU | Cold GPU | Saved | Warm CPU | Warm GPU | Saved | Same answer IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prime list | 37 | 205.7 | 186.8 | 9.2% | 146.0 | 140.5 | 3.8% | Yes |
| Rust code | 53 | 265.4 | 247.0 | 6.9% | 215.4 | 205.7 | 4.5% | Yes |
| Violin maker story | 55 | 265.8 | 245.1 | 7.8% | 212.7 | 202.9 | 4.6% | Yes |
| Locker code (128) | 128 | 406.4 | 380.6 | 6.3% | 322.3 | 318.4 | 1.2% | Yes |
| Receiving log | 614 | 1317.6 | 1286.3 | 2.4% | 1250.4 | 1230.1 | 1.6% | No |
| Locker code (797) | 797 | 1654.0 | 1622.8 | 1.9% | 1590.5 | 1580.6 | 0.6% | Yes |

The 614-token receiving log is the reason for the conservative default. Both runs returned the requested 119 grams. They agreed through the first 75 output tokens and then differed in punctuation and wording. The CPU response was 113 tokens and the GPU response was 106. Both padded prompts returned 583, although their routing decisions differed. Output agreement on these six prompts cannot guarantee agreement on other prompts.

## Where the time went

Each pair below is CPU / GPU. The shared prefix column counts identical output token IDs. Readback measures data from the device to the host. A cache fill instead copies a packed 1,277,952-byte expert into the layer's hot cache.

| Prompt | Cold fills | Warm fills | Routing readbacks | Total readback KiB | Output tokens | Shared prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prime list | 3215 / 3215 | 1465 / 1465 | 40 / 0 | 1480.0 / 46.3 | 26 / 26 | 26 |
| Rust code | 4007 / 4007 | 2507 / 2507 | 40 / 0 | 2120.0 / 66.3 | 192 / 192 | 192 |
| Violin maker story | 3925 / 3925 | 2355 / 2355 | 40 / 0 | 2200.0 / 68.8 | 188 / 188 | 188 |
| Locker code (128) | 4690 / 4726 | 2176 / 2208 | 40 / 0 | 5120.0 / 160.0 | 3 / 3 | 3 |
| Receiving log | 7038 / 7034 | 4887 / 4896 | 40 / 0 | 24560.0 / 767.5 | 113 / 106 | 75 |
| Locker code (797) | 6808 / 6842 | 4832 / 4860 | 80 / 0 | 31880.0 / 996.3 | 3 / 3 | 3 |

At 40 GPU-routed layers, a chunk returns 1,280 bytes of cache feedback per row instead of 40,960 bytes of router scores. The last chunk also returns the four-byte token ID. This reduces readback by about 97%. The much larger weight transfers remain. Each missing expert is copied once per layer per chunk in both versions. The 797-token prompt used chunks of 768 and 29. In Auto the first chunk stays on the CPU scheduler while the last chunk can use GPU routing.

## Implementation and checks

- [WGSL planner](../../../src/qwen4/kernels/prompt_route.wgsl) ranks the eight winners per row. A 256-lane workgroup orders resident hits and unique misses, protects hot slots, and writes indirect dispatch sizes for up to seven waves. Each wave fills missing weights and runs the two expert projections. Results are combined in original rank order.
- [Host integration](../../../src/qwen4/prompt.rs) uses spare logits space for the prompt plan, the existing packed weight banks and the layer's current hot cache. A shared 640 KiB lookup table improves normalization precision. The router still uses FP32 arithmetic. In a seeded test, 12 of 73,728 normalized weights differed from Rust's native exponential path. A device mismatch in slots for the IDs returned by the GPU fails the request and invalidates the affected cache mappings.
- A routed chunk returns feedback once, including when it has no head prediction. GPU-routed chunks of 128 or more rows synchronize after every eight layers except the last group so cancellation remains responsive. These waits transfer no routing data. The console separates progress waits, routing waits and result readbacks under **Requests → Profile**.
- [Tests](../../../src/qwen4/prompt.rs) check CPU cache parity, physical packed weight bits, probabilities, invalid inputs, grouped jobs and indirect counts using LRU and adaptive eviction with 64, 79, 128 and 256 slots. The [engine smoke test](../../../src/qwen4/mod.rs) exercises partial routing, cancellation, split prompts and CPU fallback.

## Reproduce

Windows, AMD Radeon RX 9070 XT, Vulkan via wgpu, native Qwen4-35B-A3B Q2_K, FP16 tiled projections for eligible prompts, 40 GPU routing layers, 64 slots per layer, adaptive eviction and fixed seven-token DFlash 2. The [benchmark](../../../src/qwen4/bench.rs) compares CPU and GPU prompt scheduling on the same loaded engine. Each cold run resets logical residency, then the same prompt runs again with the cache left by the first generation. Prompt prefix reuse and profiling are off. Round zero warms both paths. The measured order reverses between rounds. Exact comparisons use the first cold CPU response per prompt. The benchmark records numerical divergence in the `exact` field.

Unload any running model for an isolated comparison. Choose a new file path for each run.

```powershell
New-Item -ItemType Directory -Force -Path artifacts/results | Out-Null
$env:MOE_PROMPT_FILE = 'artifacts/results/prompt-reproduction.jsonl'
$env:MOE_ROUNDS = '3'
$env:MOE_CASE = 'primes,code,story,edge128,log,edge797'
cargo test --release --offline --locked --lib compare_prompt_routing -- --ignored --nocapture
Remove-Item Env:MOE_PROMPT_FILE, Env:MOE_ROUNDS, Env:MOE_CASE
cargo test --release --offline --locked --lib qwen4::prompt:: -- --ignored --nocapture --test-threads=1
```

The console and CLI reports expose `gpu_prompt_batches`, `gpu_prompt_rows`, `prefill_gpu_fills`, `prefill_route_readbacks` and `prefill_readback_bytes` without enabling profiling. A chunk counts once if any layer used the GPU planner.
