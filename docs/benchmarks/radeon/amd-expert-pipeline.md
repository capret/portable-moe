# Qwen4 expert read-ahead and interleaved transfers on AMD

**Historical experiment.** [Later prompt replays](../../guides/elastic-serving.md#repeatability-on-the-receiving-log) found intermittent routing changes with the mixed cooperative matrix kernel measured below. That kernel has been retired. The current build keeps read-ahead, defaults to separate transfers and offers a [revised overlap path with new measurements](amd-resident.md).

**The first prediction arrived 89 ms sooner on the warm 614-token log.** With DFlash 2 the median time for the complete 112-token answer fell from 1.737 to 1.645 seconds (5.3%). The change accelerates prompt processing. Decode throughput stayed near 93 tokens/s.

## Both changes together

Measured on 13 December 2026 on a Radeon RX 9070 XT 16 GB, Windows, native Rust wgpu/Vulkan, Qwen4-35B-A3B Q2_K, 2,048-token context. Both paths use the [updated DeltaNet kernel](amd-prompt-delta.md), FP16 dense prefill, matrix prompt experts, 40 GPU routing layers, automatic routing, adaptive eviction and a fixed 5,720-slot profiled expert pool. DFlash 2 uses the full vocabulary, seven proposals and adaptive verification. Its weights remain loaded with drafting off.

The table gives median prompt tokens/s. Four timed rounds alternate which kernel runs first. Cold clears logical expert residency while keeping the checkpoint loaded. Warm repeats the request after the cold answer. Both process the entire prompt without prefix reuse. The 37-token control skips matrix math. The 128- and 257-token prompts use host scheduling and get the read-ahead optimization alone. The 769-token case ends in a single token after the 768-row chunk.

| Prompt tokens | Draft | Cold previous | Cold updated | Change | Warm previous | Warm updated | Change |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 37 | DFlash 2 | 235.70 | 235.41 | -0.1% | 453.10 | 453.52 | +0.1% |
| 128 | DFlash 2 | 436.26 | 466.57 | +6.9% | 872.93 | 997.09 | +14.2% |
| 257 | DFlash 2 | 640.30 | 700.41 | +9.4% | 1,060.69 | 1,237.02 | +16.6% |
| 512 | DFlash 2 | 956.12 | 1,118.64 | +17.0% | 1,236.39 | 1,441.84 | +16.6% |
| 614 | DFlash 2 | 955.42 | 1,121.17 | +17.3% | 1,146.79 | 1,374.99 | +19.9% |
| 614 | Off | 967.08 | 1,136.40 | +17.5% | 1,170.54 | 1,405.18 | +20.0% |
| 769 | DFlash 2 | 1,086.82 | 1,273.47 | +17.2% | 1,283.56 | 1,491.05 | +16.2% |

| Receiving log, DFlash 2 | Cold previous | Cold updated | Warm previous | Warm updated |
| --- | ---: | ---: | ---: | ---: |
| Prefill including first prediction, ms | 642.65 | 547.64 | 535.41 | 446.55 |
| Decode, tok/s | 94.40 | 93.99 | 93.17 | 93.42 |
| Full model time, ms | 1,828.37 | 1,739.32 | 1,736.93 | 1,645.40 |
| Routed experts and weight copies, GPU ms | 322.62 | 227.56 | 212.73 | 121.30 |

Total time is the median of per-request sums and excludes loading, tokenization and HTTP overhead. GPU stage times come from one separate profile per configuration. On the updated warm log, the recurrent stages took 139.62 ms, now slightly above the routed experts. Cold expert execution and weight transfers still dominate. GPU and host wait times overlap.

The [combined comparison](../data/amd-expert-pipeline-trials.csv) contains 112 timed requests, 28 warm-ups and 28 profiles. Across all three comparisons, 432 requests (288 timed) matched the saved output token IDs and stopping behavior on all six prompts. The receiving log returned 119 grams for bin 17. We also checked that each pair did the same routing, cache and matrix work and accepted the same number of drafts.

## Isolating each change

These are separate, alternating A/B trials with the same model and hardware. Each row compares two variants of one optimization. Do not add the percentages. The combined comparison above measures both together against the original kernel.

| 614-token log | Cold prefill, tok/s | Warm prefill, tok/s | Warm expert GPU time |
| --- | ---: | ---: | ---: |
| [Read-ahead only](../data/amd-expert-reads-trials.csv), DFlash | 960.04 → 1,092.17 (+13.8%) | 1,150.88 → 1,353.40 (+17.6%) | 212.10 → 132.14 ms |
| [Interleaved transfers](../data/amd-expert-overlap-trials.csv) after read-ahead, DFlash | 1,090.39 → 1,124.02 (+3.1%) | 1,351.05 → 1,378.11 (+2.0%) | 132.35 → 121.00 ms |
| Read-ahead only, greedy | 966.60 → 1,099.85 (+13.8%) | 1,167.84 → 1,377.91 (+18.0%) | 209.25 → 129.39 ms |
| Interleaved transfers after read-ahead, greedy | 1,094.85 → 1,136.10 (+3.8%) | 1,373.72 → 1,404.20 (+2.2%) | 129.47 → 119.76 ms |

The warm DFlash log scheduled transfers of the down projections for 2,179 of 2,192 fills alongside gate/up. Both versions moved 2,801,270,784 bytes. On an empty expert cache, all 7,023 fills used the mixed dispatch. The warm 512- and 769-token retrieval cases put just 95 of 581 and 226 of 740 fills on that path. The isolated transfer benefit there was only 0.1% and 0.3%, within run-to-run variation.

## Implementation at the time of measurement

- [Read-ahead](../../../src/qwen4/expert_kernel.rs) applies to the cooperative matrix expert path with either CPU or GPU scheduling. Each lane issues its input and weight reads for a 256-value quantization block before consuming the 16 consecutive steps. Fixed offsets let the compiler reuse packed words and block scales. The [matrix operations](../../../src/qwen4/kernels/expert_multiply.wgsl) keep the same order, FP16 inputs and FP32 accumulation. A paired tile processes 32 rows with 128 lanes. A single tile uses 64 lanes and each supplies two weight fragments.
- [GPU scheduling](../../../src/qwen4/kernels/prompt_route.wgsl) first copies the Q2_K gate and up sections of each missing slot. The original mixed dispatch spread four rows of copy workgroups per miss across paired gate/up work. The [current dispatch](../../../src/qwen4/kernels/expert_overlap.wgsl) uses scalar jobs instead. The copy groups write the disjoint Q4_K down section. The subsequent down dispatch reads it after the compute barrier. Waves without eligible jobs copy the entire slot. There is no additional host readback, expert format conversion or second weight pool.
- In the console, **Requests → Expert matrices** reports the number of fills with interleaved down weights. Rust reconstructs this count from the verified slot assignments. The native field is `interleaved_fills`. The amount of simultaneous execution depends on the GPU and driver.
- The portable default remains `--expert-kernel standard`. The optimized console uses `--expert-kernel matrix`. Automatic GPU planning of long matrix prompts requires at least 512 new rows in a chunk, 40 GPU routing layers and at least 64 expert slots per layer on average. Short chunks of 9–63 rows can also use GPU routing but skip matrix arithmetic. Single-token decoding and DFlash verification are unchanged.

## Validation

The [isolated GPU test](../../../src/qwen4/expert_kernel.rs) checks the new and previous matrix results bit for bit on layers 0, 21 and 39, including inactive and padded jobs. Maximum relative L2 error against the separate scalar path was about 0.000621. The [transfer test](../../../src/qwen4/prompt.rs) exercises a 44-slot pool, 64 real experts, cold misses, all hits, multiple waves and padding. It compares every expert output with the serial schedule and every resident slot byte with the checkpoint.

The results cover one RX 9070 XT and this checkpoint. Cooperative matrices, shader compilation and workgroup scheduling depend on the adapter and driver. Changing from scalar to matrix arithmetic can change generation. These tests keep the matrix precision fixed.

## Repeating the workload

Current builds use the revised scalar overlap implementation in these commands. The earlier kernel has been retired. Unload other models first. The engine requires the local GGUF shards and DFlash 2 weights even for the greedy control. Each run needs a fresh output path.

```powershell
cargo test --release --offline --locked --lib -- --ignored --test-threads=1 matrix_expert_parity interleaved_expert_parity prompt_plan_matches_cpu
$env:MOE_CASE = "log,primes,edge128,edge257,edge512,edge769"
$env:MOE_ROUNDS = "4"
$env:MOE_SLOTS = "143"
$env:MOE_MAX_TOKENS = "256"
$env:MOE_DRAFT = "7"
$env:MOE_EXPERT_PIPELINE_FILE = "artifacts/results/pipeline-dflash.jsonl"
cargo test --release --offline --locked --lib compare_expert_pipeline -- --ignored --nocapture
$env:MOE_CASE = "log"
$env:MOE_DRAFT = "0"
$env:MOE_EXPERT_PIPELINE_FILE = "artifacts/results/pipeline-greedy.jsonl"
cargo test --release --offline --locked --lib compare_expert_pipeline -- --ignored --nocapture
python tools/summarize_grouped_prefill.py --pipeline artifacts/results/pipeline-dflash.jsonl artifacts/results/pipeline-greedy.jsonl --csv artifacts/results/pipeline.csv
```

For read-ahead alone, use `compare_expert_reads`, `MOE_EXPERT_READS_FILE` and `--reads`. For transfers alone, use `compare_expert_overlap`, `MOE_EXPERT_OVERLAP_FILE` and `--overlap` with `log,edge512,edge769` for DFlash and `log` for greedy. The small resident-weight benchmark `time_matrix_tiles` rotates the original kernel and 4-, 8- and 16-step reads over 128 layer-21 experts. It excludes weight transfer and all other model stages.
