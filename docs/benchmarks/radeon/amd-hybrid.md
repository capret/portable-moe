# CPU and GPU expert execution on the RX 9070 XT

**Leave CPU experts off for speed on this system.** Running cold experts on the Ryzen saved GPU weight uploads on every tested workload. Throughput dropped even with just four hybrid layers.

## Results

Windows, Ryzen 5 9600X, Radeon RX 9070 XT, Vulkan through wgpu, native Qwen4-35B-A3B Q2_K. All configurations kept the same 40 packed banks, [profiled layout](amd-cache-layout.md), adaptive eviction, automatic prompt routing and tiled FP16 prefill. Each request started with an empty logical expert cache and no prefix reuse. Profiling was off.

| Decode mode | Hybrid layers | Decode tok/s | Change | Weight uploads | Change | CPU calls | Layer routing waits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 60.39 | — | 30.11 GB | — | 0 | 0 |
| Greedy | 4 | 57.92 | −4.10% | 28.08 GB | −6.76% | 2,481 | 2,004 |
| Greedy | 40 | 40.39 | −33.12% | 13.94 GB | −53.70% | 19,344 | 20,040 |
| DFlash 2 Auto | 0 | 82.06 | — | 37.31 GB | — | 0 | 0 |
| DFlash 2 Auto | 4 | 79.66 | −2.92% | 35.00 GB | −6.20% | 2,439 | 912 |
| DFlash 2 Auto | 40 | 62.03 | −24.40% | 19.84 GB | −46.83% | 18,853 | 9,280 |

Each row pools 12 timed requests with 501 decode advances. A prediction of the end token counts as an advance. Prefill includes the first prediction. The four prompts cover a list of primes, a receiving log, Rust code and a story. The output limit was 48 tokens, or 40 for the primes. Each prompt and mode had one warm-up and three timed trials per configuration, rotating the order across timed rounds. The earlier six-prompt layout benchmark used longer outputs, so use the zero-layer control in this table for comparison. [All 96 trials](../data/amd-hybrid-trials.csv) include the warm-ups as round 0.

All 96 generations matched their prompt's GPU greedy token IDs and stopping behavior. One separate shader test compared nine real expert outputs across layers 0, 21 and 39. The largest observed absolute difference was about 3.2 × 10⁻⁷. Rounding can change future token decisions on other prompts. A separate 8-slot prompt-lookup check without packed banks matched the GPU IDs through eight replays.

## Execution and accounting

The final N layers use host routing during decode, verification and replay. Earlier layers retain their configured routing. Prefill is unchanged. Each hybrid layer reads the router scores and 2,048 input floats together. An expert already in VRAM or selected by several rows stays on the GPU. A nonresident expert selected once in this window can bypass the GPU cache once per request. The next miss for that expert uploads it. This rule prevents repeated CPU work on hot experts.

The engine submits the GPU experts and shared projections before the CPU work. A bounded Rayon pool computes Q2_K gate and up, SwiGLU and Q4_K down directly from the mapped shards. AVX2 and FMA are selected at runtime on supported x86-64 hosts. Other hosts use the scalar implementation. Each CPU call sends an 8 KiB weighted result to its original rank in the top-eight sum. The GPU combines all contributions in order. Changing the layer count resets prefix reuse.

Each hybrid layer requires a routing wait even on a cache hit. With 40 hybrid layers and greedy decoding, the CPU expert work averaged 3.73 ms per advance and queue submission time increased from 2.68 to 5.79 ms per advance. These timings can overlap GPU computation. The comparison changes scheduling and expert placement together, so it cannot isolate the cost of each change. Auto can also change how many proposals it makes.

Weight uploads count GPU fills × 1,277,952 bytes. Misses include CPU bypasses, so fills equal misses minus CPU calls. CPU result bytes and readbacks are recorded separately. For Auto with 40 hybrid layers they totaled 154.44 MB and 284.96 MB respectively during timed decode. These counters measure payloads and exclude API overhead, filesystem paging and unrelated transfers. The test measured neither physical PCIe traffic nor energy. The GPU cache allocation is unchanged.

## Use and reproduce

In native Chat settings choose **CPU experts** for the next message. Requests shows CPU calls, time and result size. Enable **Profile stages** for queue times and routing waits. Native API jobs accept `cpu_expert_layers` from 0 through 40. The CLI accepts the same range.

```powershell
cargo run --release --offline --locked -- native --cpu-expert-layers 4 --gpu-route-layers 40 --cache-policy adaptive --cache-layout profiled --prefill-kernel f16 --draft auto --profile --prompt "List the first eight prime numbers in ascending order, separated by commas." --tokens 40
```

Unload other models before running the benchmark. Use an unused output filename. The full test needs the three local GGUF shards, the separate DFlash 2 checkpoint, sufficient RAM for the packed banks and mapped weights, and a Vulkan adapter with the required mappable buffers.

```powershell
cargo test --release --offline --locked --lib cpu_experts_match_shader -- --ignored --nocapture
$env:MOE_HYBRID_FILE = "artifacts/hybrid-comparison.jsonl"
$env:MOE_CASE = "primes,log,code,story"
$env:MOE_MAX_TOKENS = "48"
$env:MOE_ROUNDS = "3"
cargo test --release --offline --locked --lib compare_hybrid -- --ignored --nocapture
```
