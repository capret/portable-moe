# Qwen4 short-window decode on AMD

On 13 December 2026, the new DeltaNet verifier delivered most of the measured gain on two prompts. Both changes are opt-in with `--short-windows` for `native` and `console --native`. The library equivalent is `LoadOptions::short_windows`.

**Scope.** The operator powered off the machine during the story benchmark after it failed to wake. The cause of the wake failure is unknown. Only the two workloads with complete rounds are included. Eight partial story records are excluded. The planned JSON case never ran. These trials measure changes within the native engine on two prompts. Long-run stability and performance relative to other engines remain untested in this comparison.

## Measured results

Median decode tokens/s on a Radeon RX 9070 XT 16 GB, native Rust wgpu/Vulkan with Qwen4-35B-A3B Q2_K and DFlash 2. Each column uses four timed rounds. The final two columns include prefill and the last GPU wait.

| Prompt | Previous | Projection only | Verifier only | Both | Decode gain | Previous time | Both time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Receiving log, 614 input, 112 output | 93.08 | 94.89 | 97.26 | 98.24 | +5.55% | 1,748.62 ms | 1,685.19 ms |
| Primes, 37 input, 26 output | 185.54 | 184.90 | 193.21 | 194.01 | +4.57% | 297.30 ms | 291.35 ms |

All 48 complete-case requests matched the original implementation's token IDs and EOS decision. For each case the proposal counts, accepted counts, batch widths and cache misses also matched. A separate profile of the log showed recurrent GPU time of 209.13 ms with the previous kernels and 170.75 ms with both changes. Profiling samples are excluded from the medians.

| Prompt | Passes by target batch size | Accepted / proposed | Target rows | Decode misses |
| --- | --- | ---: | ---: | ---: |
| Receiving log | 7 × 1 row, 38 × 4 rows, 4 × 8 rows | 63 / 142 | 191 | 1,863 |
| Primes | 1 × 6 rows, 3 × 8 rows | 22 / 26 | 30 | 824 |

The primes request has no short target batches. Its projection-only result was 0.34% below the control. The small difference between the verifier-only and combined results on this prompt could be noise.

## Implementation

- [Projections](../../../src/qwen4/kernels/window.wgsl) specialize the number of active rows. Each group of 64 lanes reads four stripes of weights ahead and shares them across the active rows, preserving FP32 dot-product order. Eligible tiled Q8 and BF16 projections require a multiple of 1,024 input columns. Wider batches, different weight types and other shapes keep their previous dispatch. The output head honors the source row offset.
- [DeltaNet](../../../src/qwen4/kernels/delta.wgsl) keeps a state column private to each lane while processing a speculative block. It stages up to four query/key rows at a time and records the updates in the existing [recovery journal](../../../src/qwen4/kernels/recovery.wgsl). Committing a prefix applies only accepted updates. This applies to verification widths two through eight. The flag does not change the proposal acceptance rule.
- The native report's `decode_windows[i]` counts target passes with `i + 1` rows. Weighted counts equal `decode_rows`, including rejected positions. One-row passes include greedy fallback. The counter excludes prompt processing and draft model calls.

## Measurement method

The same loaded engine used the [existing prompt optimizations](amd-expert-pipeline.md), 40 GPU routing banks, 5,720 profiled expert slots (143 per layer on average), adaptive eviction, FP16 prefill, matrix prompt experts, full draft vocabulary, seven proposals and adaptive verification. Each request cleared logical expert residency and reused zero prefix tokens. The order rotated across timed rounds. Each case had four variants, one warmup per variant, four timed rounds and one separate profile per variant.

Decode throughput divides generated steps by decode time plus the final GPU wait. Steps count visible tokens plus EOS, less the first prediction from prefill. Request time sums prefill, decode and the final wait. It excludes model loading and HTTP overhead. [All 48 trial rows](../data/amd-short-windows-trials.csv) include the original times, GPU profile samples and batch counts.

Validate the original local capture and select only complete cases with

```powershell
python tools/summarize_windows.py artifacts/results/window-isolate.jsonl --isolate --cases primes,log
```

Omitting the case filter rejects the incomplete story series. Add `--csv` with a new file path to export. The original capture predates the configurable bank count and used all 40 banks.

The smaller Vulkan tests exercise both verifier paths and every accepted prefix at widths two to eight, with and without PLE. The projection test reads slices of the local GGUF, clears outputs to NaN and checks both active values and untouched padding.

```powershell
cargo test --release --locked --lib -- --ignored --test-threads=1 qwen4::shader_validation window_projection_parity journal_prefix_parity prompt_delta_parity
```

The manual `compare_short_windows` benchmark now defaults to 64 slots per layer and zero GPU routing banks. The original 40 banks alone use about 12.2 GiB of host-visible memory. Measurements with these smaller defaults are a separate configuration. The following command loads the full checkpoint and DFlash 2, so the smaller tests above are preferable for kernel checks.

```powershell
$env:MOE_SHORT_WINDOW_FILE = "artifacts/results/window-small.jsonl"
$env:MOE_CASE = "primes,log"
$env:MOE_DRAFT = "7"
$env:MOE_ROUNDS = "4"
$env:MOE_ISOLATE = "1"
$env:MOE_MAX_TOKENS = "256"
$env:MOE_GPU_LAYERS = "0"
$env:MOE_SLOTS = "64"
cargo test --release --locked --lib compare_short_windows -- --ignored --test-threads=1
python tools/summarize_windows.py $env:MOE_SHORT_WINDOW_FILE --isolate
```
