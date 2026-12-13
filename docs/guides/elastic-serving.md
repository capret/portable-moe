# Elastic serving on the RX 9070 XT

Qwen4-35B-A3B Q2_K runs directly on the Rust engine and wgpu/Vulkan. All inference measurements here use one Radeon RX 9070 XT on Windows. The [project setup](native.md) describes the model files. The examples start unloaded so you can inspect the options first.

```powershell
pnpm --dir web build
cargo build --release --locked
.\target\release\portable-moe.exe adapters
.\target\release\portable-moe.exe --adapter 0 info
.\target\release\portable-moe.exe --adapter 0 console --native --max-running auto --target-rows auto --context auto --kv-cache f16 --start-unloaded
```

Use the index for your own device. Omitting `--adapter` keeps normal device selection. Explicit selection conflicts with `CUBECL_WGPU_DEFAULT_DEVICE` and fails if the index is unavailable. Burn, CubeCL, the native graph and the memory planner all use the same selected Vulkan device. The test machine listed the discrete Radeon at 0 and its integrated graphics at 1. The release rejected 999. Device indices can change between driver versions.

Separate worker processes can pin different adapters and listen on different `--port` values. Each needs memory for the model, routing banks and its own sessions. There is no shared request router, cross-device KV, peer transfer or model splitting. The same 6 MiB Qwen4 expert slice passed the CPU reference check at batch sizes one and eight on both AMD devices, in separate processes. Only the discrete GPU ran the full model.

## Controls and trade-offs

| Native console option | Behavior | When to use |
| --- | --- | --- |
| `--elastic-experts` | Lend unused GPU KV capacity to the expert cache. Off by default. | Repeated short requests with a large shared context and spare GPU pages. Inspect resize costs. |
| `--share-prefixes` | Copy a compatible idle checkpoint between named cache-enabled chats. Off by default. | A single trust group reusing a complete conversation prefix. |
| `--target-rows auto` | Compare eight and 16 rows using committed token rate, acceptance and expert traffic. | Mixed concurrent workloads. The default fixed limit is eight. |
| `--target-rows 8` through `32` | Request a fixed combined window, bounded by storage limits and eight rows per active slot. | Several simultaneous requests with accurate guesses. |
| `--kv-cache int4` | Store signed four-bit target keys and values with separate FP32 scales per 64 channels. Experimental. | A smaller attention pool when quality has been checked on the workload. |

Pool features require `--max-running auto` or a fixed value from two to eight. Choose settings before loading. The console exposes these in the load dialog and reports counters in **Slots** and **Requests**. The load API accepts `elastic_experts`, `share_prefixes`, `target_rows` and `kv_cache`. Omit the host-only `kv_migration` field for a GPU-only pool.

### Lending and reclamation

The [allocator](../../src/qwen4/pages/elastic.rs) subtracts the greater of current GPU backing and the next power of two covering all reservations. It only expands at an empty GPU arena boundary and contracts before larger reservations are mapped. It accounts for old and replacement buffers coexisting, never lends host pages and keeps the original expert budget as a floor. A failed optional allocation suppresses further expansion. Compaction preserves the preferred survivors and rebinds the router. See `pool.elastic` for bonus slots, payload bytes copied, evictions and time spent resizing.

With standard FP32 kernels a 1,280-slot base borrowed 112 slots (136.5 MiB). A large second reservation forced their return while the first chat was decoding. Its 48 output tokens matched the original before and after regrowth. The test copied 819 MiB over the cycle. The equivalent matrix test with a 5,120-slot base borrowed 64 slots (78 MiB) and copied 1,406.44 MiB. It passed the same cancellation and token checks. A larger cache can cost more than it saves.

In a separate 614-token receiving-log test with the release transfer schedule, the 48 additional slots available at this reservation size reduced warm decode misses from 2,555 to 2,545. Across six warm runs per setting the median decode rate was 122.73 tokens/s fixed and 123.17 tokens/s with lending. A fresh process reversed the small difference, with 123.56 tokens/s fixed and 123.26 with lending. [Raw runs](../benchmarks/data/amd-elastic-log.csv) use four blocks of four requests per process. Trial zero of each block is excluded from the medians. The CPU was building the release during some of these diagnostics. No claim of a throughput improvement follows from these cache tests.

### Checkpoint copies

The [copy path](../../src/qwen4/pages/prefix.rs) needs an exact match of the donor's entire processed token sequence, compatible expert settings and valid draft history when drafting. Active chats never donate. The destination receives separate pages and copies of recurrent state, sparse keys and draft rings. Additional reservations can evict an idle donor, in which case the prompt runs normally. No partial search inside a recurrent checkpoint is attempted. The copy consumes memory and can reveal prior cache activity through timing. Leave this disabled for unrelated users.

A DFlash test reused 2,138 tokens and processed 21 new ones. Cancelling one recipient left the source reusable. Two copies carried 287,457,280 bytes in total. The `prefixes.bytes` counter is logical payload. Same-buffer copies also pass through scratch.

### Verification and traffic

The [controller](../../src/qwen4/target_rows.rs) estimates bytes moved from the expert fill count times packed expert size. These are logical bytes per committed token, independent of PCIe hardware counters. If the probe has at least two samples, time per token is over 4% worse and traffic increased, it can skip the remaining probe steps. Higher transfer volume alone never ends a probe. See `adaptive_rows.last_trial` and `transfer_stops`. Auto never selects 24 or 32.

For the following exploratory sweep, eight counting prompts generated 48 tokens each, using DFlash 2 with reduced vocabulary, adaptive windows, FP16 KV, 104 average expert slots per layer and a shared 2,048-token pool. Timing includes admission, prompt processing, generation and release. All 384 output IDs matched across all eight passes. Each column reports aggregate output tokens per second. The first sweep started cold and the return sweep immediately followed it.

| Combined rows | Increasing width | Decreasing width |
| ---: | ---: | ---: |
| 8 | 102.67 | 170.25 |
| 16 | 165.95 | 167.79 |
| 24 | 174.94 | 176.10 |
| 32 | 183.80 | 183.80 |

The large warm-up effect at eight rows makes the first result a poor baseline. This is a short workload with high acceptance. Sequence concurrency remains capped at eight and the FIFO queue at 16. A separate standard FP32 prompt lookup test reached 32 rows, cancelled and replaced a request, and matched isolated greedy output for all eight prompts.

### KV storage

| Target format | Bytes per token | 8,192 tokens | Bytes per 64-token page |
| --- | ---: | ---: | ---: |
| FP32 | 47,360 | 370 MiB | 3,031,040 |
| FP16 | 26,880 | 210 MiB | 1,720,320 |
| INT8 | 17,280 | 135 MiB | 1,105,920 |
| INT4 | 12,160 | 95 MiB | 778,240 |

Figures include ten target attention layers, scales and FP32 sparse index storage. They exclude private recurrent state, DFlash rings, model weights and temporary buffers. Both integer formats use FP16 DFlash rings. INT4 changes the KV precision only. Expert gate/up weights remain Q2_K and down projections remain Q4_K.

The packing check compared 131,072 components with a scalar quantizer. Attention agreed with the same dequantized reference within 1.2e-8 on the tested input. Both INT4 and INT8 passed a 2,108-row prompt and 35 additional rows using host-backed KV. These checks do not establish quality equivalence across prompts.

## Release console tests

- **INT4, 8,192 tokens, 91 MiB host budget**. Six GPU pages and 122 host pages. Eight active requests and two queued. Auto measured 4,992,000 expert bytes per token at eight rows and 3,414,528 at 16 and retained 16 in that trial. Cancelling one queued and one active request let the next request answer 42 in the released slot. After nine cancellations and one completion, backed pages returned to zero. A 2,267-token retrieval prompt answered 583. The first run recorded five promotions and five demotions. The final build recorded four of each (6,225,920 bytes) and zero interleaved expert fills on the retrieval prompt. A different chat reused 2,270 tokens and answered 583 again.
- **FP16, 8,192 tokens, GPU-only, 32 rows**. Eight 80-token replies reached 32 rows and 22 wide steps. The engine borrowed up to 80 extra expert slots above 4,160, returned 32 and copied 199,360,512 bytes. Resizing took 44.6 ms in the initial run and 33.1 ms on the final build. Backed pages reached zero after completion. Both tests unloaded cleanly.
## Expert transfer experiment

The [prompt experiment](../benchmarks/radeon/amd-expert-pipeline.md) overlaps selected transfers with prompt computation. Matrix tiling and 256-value read-ahead remain enabled. Prompt transfers are separate by default. The [new prompt option](../benchmarks/radeon/amd-resident.md) combines Q4_K transfers with scalar gate and up work. A separate [test-only decode path](../../src/qwen4/generate/continuous/gpu_tests/overlap.rs) copies Q4_K down projections alongside Q2_K gate and up workgroups. Mixed hits, misses and repeated assignments produced identical gate activations and packed weights in the Vulkan test.

For a single counting request, 112 average slots per layer and a 4,096-token pool, all 20 passes produced the same 96 output tokens. Each mode warmed once, then alternated in pairs. The [raw trials](../benchmarks/data/amd-decode-overlap.csv) include warm-ups at indices 0 and 1 per draft length. Medians of the remaining four decode measurements per setting follow.

| Mode | Separate fills, tok/s | Interleaved, tok/s |
| --- | ---: | ---: |
| Greedy | 81.32 | 81.37 |
| DFlash 2, seven guesses | 293.09 | 290.49 |

The extra path showed no consistent benefit and stays out of the release executable. The counting result alone cannot establish general parity.

## Repeatability on the receiving log

One accelerated replay of a 614-token receiving log changed the continuation while preserving the requested value of 119. Another trace found different routing at layer 11 on the first prompt row, before speculative decoding, while elastic growth was switched off. The prompt-only diagnostic then matched all routes in 30 trials across GPU routing with and without interleaving and CPU routing. A separate sequence of 16 full generations matched the prompt routes, first token and output length. Stricter replays caught two more differences at layer 24 on row 0 and layer 12 on row 2. Both were running interleaved GPU prefill. These observations do not identify the cause. Discard timing comparisons where output IDs or expert assignments differ.

The [replay tests](../../src/qwen4/generate/continuous/gpu_tests/elastic.rs) check first-chunk routing IDs per layer as well as the complete output sequence. With separate transfers, two independent processes each passed 32 full replays, 16 in each test. Each group matched its reference assignments and all generated tokens. The sample covers one prompt on one discrete adapter. The first test varies lending. The second varies the prompt routing path and keeps the same cache budget. Both include a larger peer reservation, cancellation and regrowth check. The `interleaved_log_routing` diagnostic originally exposed failures with the mixed cooperative matrix kernel. It now exercises [the replacement](../benchmarks/radeon/amd-resident.md) and checks that the requested transfer path actually runs. `resident_overlap` compares complete outputs and routing across the profiled and resident layouts and checks that fully resident layers incur zero misses.

## Reproduction

The following commands use the project's checkpoint locations. Build the release executable and fetch the expert slice as described in the [setup instructions](native.md) before the adapter check. Run each GPU test in a fresh process with other inference servers unloaded. The first commands cover standard Vulkan. The accelerated tests require the matrix, FP16 and host-mapping capabilities described in the [README](native.md), plus the DFlash checkpoint.

```powershell
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
.\target\release\portable-moe.exe --adapter 0 qwen-expert
cargo test --release --locked --lib -- --ignored --nocapture --test-threads=1 packed_kv_roundtrip qsa_tests overlap_weights_and_activations gpu_window_matches_cpu_cache_and_weights
cargo test --release --locked --lib -- --ignored --nocapture --test-threads=1 portable_elastic continuous_portable_host_kv continuous_int4_host_kv wide_prompt_lookup
cargo test --release --locked --lib -- --ignored --nocapture --test-threads=1 checkpoint_copy extended_verification direct_overlap accelerated_elastic repeat_log_routing interleaved_log_routing resident_overlap interleaved_expert_parity
```
