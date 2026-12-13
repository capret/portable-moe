# Qwen4 single-token GPU routing on the RX 9070 XT

The full 40-layer path removed all per-layer routing waits on greedy decode. Median throughput increased by 20.6% on the short prompt and 19.2% on the longer one relative to the default. The tradeoff is a 12.19 GiB host-visible copy of packed expert weights and additional startup time. The default stays at zero GPU routing layers.

## What changed

Each enabled layer packs all 256 experts into a 312 MiB buffer at load. On the tested Radeon, wgpu's Vulkan backend places this buffer in host-visible memory. A separate 64-slot VRAM cache still holds the hot experts. The loader releases file mapping views in groups of four layers to reduce memory pressure while copying. Allocation and placement depend on the adapter and driver.

For each single-token prediction, Rust sends the inverse slot map and the eight lowest-priority slot candidates for each enabled layer. One WGSL workgroup ranks the 256 scores, breaks ties by expert ID and normalizes the eight winners. It protects all selected residents before assigning slots to misses. A second shader copies only missed experts into the cache as packed 32-bit words. The existing fused expert kernels consume those slots.

The final token readback includes eight expert ID and slot pairs per enabled layer. Rust checks each assignment against the selected eviction policy (LRU by default or [adaptive](../benchmarks/radeon/amd-residency.md)) and updates the console counters. A failure invalidates the affected cache mappings. [Speculative verification](../benchmarks/radeon/amd-verify-routing.md) extends this approach to eight rows. [Prompt routing](../benchmarks/radeon/amd-prompt-routing.md) handles larger groups. Replay without a prediction uses the CPU scheduler.

## Measurements

These results precede the [attention and recurrent kernel changes](../benchmarks/radeon/amd-kernels.md). The commands below select the earlier shaders.

Three warm runs per row with profiling, prompt reuse and drafting off, Qwen4-35B-A3B Q2_K, one greedy sequence, 64 cache slots per layer, a 768-token prefill limit and a 2,048-token context. Each mode runs its own warm-up. Timed trials reset the logical cache. To avoid repeatedly allocating 12.19 GiB, trials run in blocks in the order shown. Scheduling, clocks and OS caching can affect small differences.

| Prompt | Expert source and routing | Median prefill tokens/s | Median decode tokens/s |
| --- | --- | ---: | ---: |
| 37 tokens, eight primes | Mapped GGUF, CPU | 116.0 | 45.77 |
| | Packed banks, CPU | 148.5 | 48.42 |
| | Packed banks, GPU | 148.2 | 55.22 |
| 614 tokens, receiving log | Mapped GGUF, CPU | 284.1 | 32.12 |
| | Packed banks, CPU | 295.4 | 34.23 |
| | Packed banks, GPU | 293.7 | 38.29 |

Compared with CPU routing from the same packed banks, GPU routing increased median decode by 14.0% and 11.9%. Both packed modes use the same prefill implementation. Preparing the banks took 16.2 and 21.9 seconds in these trials, excluded from the rates. For a single short request, that startup cost outweighs the savings. The same loaded engine can serve many requests. Local raw measurements

All 18 measured outputs matched the control token IDs and end-of-sequence status. The short answer had 26 visible tokens and the long answer had 110. This is workload-specific evidence. Floating-point math can differ on other inputs and adapters. These trials compare implementations in this repository on one AMD GPU. They do not measure Basalt or isolate the contribution of any NVIDIA kernel.

On a separate profiled run of the receiving log, 110 decode steps made 4,400 routing readbacks on the default path and zero with all routing layers enabled. Both needed 110 output readbacks. The readback payload fell from 4,506,040 to 141,240 bytes. Both fetched 6,613 missed experts, or 8.45 GB, during decode. GPU routing changes when the CPU waits and how weights are fetched. It still requires memory bandwidth. The GPU timing for mixing and routing includes GPU cache fills. Local profile records

## Reproduce

Unload other models first. Use a fresh output filename. Use `MOE_GPU_LAYERS` between 1 and 40 to measure partial routing. `banked` uses the packed buffers but makes every selection on the CPU. `routed` enables the GPU path. Setting `MOE_PROFILE` to 1 adds profiling.

```powershell
$env:MOE_REFERENCE_MIXERS = "1"
$env:MOE_VARIANTS = "optimized,banked,routed"
$env:MOE_GPU_LAYERS = "40"
$env:MOE_ROUNDS = "3"
$env:MOE_MAX_TOKENS = "256"
$env:MOE_PROFILE = "0"
$env:MOE_BENCH_FILE = "artifacts/routing-comparison.jsonl"
cargo test --release --offline --locked --lib compare_variants -- --ignored --nocapture
```

The shared wgpu setup enables mappable primary buffers when available. An explicit `CUBECL_WGPU_DEFAULT_DEVICE` selects CubeCL's standard setup, which disables that feature in this version. The default CPU routing mode works without host-visible storage bindings.
