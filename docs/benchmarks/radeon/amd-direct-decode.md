# Direct expert routing and one-token DeltaNet on AMD

We benchmarked Qwen4-35B-A3B Q2_K on the Radeon RX 9070 XT 16 GB under Windows on 13 December 2026. The native Rust engine used wgpu and Vulkan. Both sides used [advance command recording](amd-recording.md), grouped compute passes and the same quantized weights. This comparison measures changes within the native engine.

## Paired release results

The release uses blockwise ranking and the one-token DeltaNet kernel with the existing expert copy grid. Median decode rates below use six alternating timed pairs per prompt. Wall times are also medians. Each rate is in tokens/s.

| Prompt | Draft | Previous | Selected | Change | Previous wall (ms) | Selected wall (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Primes | Off | 89.60 | 94.50 | +5.47% | 452.05 | 437.28 |
| Receiving log | Off | 91.83 | 97.15 | +5.80% | 1,777.09 | 1,709.84 |
| Primes | DFlash 2 | 206.68 | 209.14 | +1.19% | 287.06 | 285.22 |
| Receiving log | DFlash 2 | 108.32 | 110.03 | +1.57% | 1,597.50 | 1,582.07 |
| JSON squares | DFlash 2 | 276.26 | 279.02 | +1.00% | 909.26 | 902.26 |

All 30 timed pairs improved decode throughput. Pooled throughput, calculated from total steps and total decode time including the final wait, rose **5.82%** for greedy (91.27 to 96.57 tokens/s) and **1.31%** with DFlash 2 (177.68 to 180.02 tokens/s). Only the receiving log used any one-row target steps with drafting enabled, seven out of 49. The primes and JSON drafting runs benefited from ranking alone.

All 255 requests across the four series matched token IDs and EOS by prompt. Within each series the verification widths, proposals, acceptances, cache misses and transferred weight bytes matched. [Greedy pairs](../data/amd-direct-greedy.csv) · [DFlash 2 pairs](../data/amd-direct-dflash.csv)

## What runs in the release

- [Expert ranking](../../../src/qwen4/kernels/route.wgsl) still ranks all 256 scores for each token and keeps eight experts. Each lane compares groups of 16 scores in four vectors, then sums the counts. An equal score wins only for a lower expert ID. The softmax and eviction policy stay the same. This path handles direct GPU routing. Prompt routing and multi-wave verification retain the scalar ranker.
- [One-token DeltaNet](../../../src/qwen4/kernels/delta.wgsl) stages the query and key once per workgroup and updates the live state in a single pass. The compiler sees constant indices for each of the 128 values in a column. This avoids the variable row loop and preserves the FP32 update order. It applies to greedy steps, including greedy fallback during drafting. Multi-row verification keeps its journal.
- Both changes are part of `--short-windows`. They use standard WGSL operations and require no additional expert banks. Results are specific to this GPU and these prompts.

## Screening the three changes

Five variants rotated through all five positions in five timed rounds. Each column gives median decode tokens/s. The last column includes the experimental copy grid. The paired release comparison measures only the two selected kernels.

| Prompt | Draft | Previous | Ranking only | Copies only | DeltaNet only | All three |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Primes | Off | 90.22 | 92.02 | 90.22 | 92.97 | 94.98 |
| Receiving log | Off | 91.91 | 93.90 | 92.08 | 94.99 | 97.28 |
| Primes | DFlash 2 | 207.00 | 209.34 | 205.85 | 207.17 | 208.04 |
| Receiving log | DFlash 2 | 108.41 | 109.99 | 108.00 | 108.74 | 110.35 |
| JSON squares | DFlash 2 | 276.53 | 279.22 | 276.30 | 276.49 | 279.22 |

The test-only copy kernel packs each unique cache miss into a list. A fixed grid of 128 workgroups processes that list. The existing kernel launches 128 groups per assignment and returns immediately for resident or repeated experts. Both transfer 1,277,952 bytes per miss. The fixed grid reduced scheduled workgroups but left traffic unchanged. On DFlash 2 it was 0.08% to 0.55% slower in isolation. The release keeps the original copy grid.

[Greedy screening data](../data/amd-direct-kernels-greedy.csv) · [DFlash 2 screening data](../data/amd-direct-kernels-dflash.csv)

## Correctness and measurement

The Vulkan fixtures compare the one-row DeltaNet output and the entire live state bit for bit with the original kernel. In one isolated timing, a layer took 32.72 microseconds with the old kernel, 34.21 with the general multi-row kernel and 10.85 with the new one. These times only cover DeltaNet. The routing fixtures check ties, signed zero, nonfinite inputs, both eviction policies, repeated experts, pinned slots and raw quantized words. A full batch of 64 distinct misses is followed by the same batch with all 64 assignments resident.

The benchmark uses 40 GPU routing layers and 143 expert slots per layer on average, profiled layout, adaptive eviction, FP16 prompt projections and matrix prompt experts. DFlash 2 stays loaded. Drafted runs use up to seven proposals, adaptive verification and the full draft vocabulary. The engine resets logical residency before each request and reuses no prompt prefix.

Each series excludes a warmup and a separate timestamp run for each variant. Rates divide visible tokens plus EOS less the first prediction from prefill by decode time plus the final GPU wait. Wall time includes tokenization, prefill, decode, buffer cleanup and the last GPU wait. Model loading and HTTP are excluded. Stage profiles disable command recording in advance and grouping, so they are diagnostic only.

## Reproduction

The full model uses 12.19 GiB of host-visible routing banks in addition to the weight cache. Unload other full models first. Use a fresh output path for each series.

```powershell
cargo test --release --offline --locked --lib -- --ignored --test-threads=1 --nocapture gpu_window_matches_cpu_cache_and_weights gpu_routes_pin_hits_and_preserve_packed_words prompt_delta_parity journal_prefix_parity decode_fusion_parity qwen4::shader_validation
$env:MOE_COMPARE_KERNELS = "1"
$env:MOE_COMPARE_RECORDING = "0"
$env:MOE_COMPARE_INLINE = "0"
$env:MOE_COMPARE_SCHEDULE = "0"
$env:MOE_COMPARE_DECODE_EXPERTS = "0"
$env:MOE_ISOLATE = "0"
$env:MOE_SHORT_WINDOW_FILE = "artifacts/results/direct-new.jsonl"
$env:MOE_CASE = "primes,log,json"
$env:MOE_DRAFT = "7"
$env:MOE_MAX_TOKENS = "256"
$env:MOE_GPU_LAYERS = "40"
$env:MOE_SLOTS = "143"
$env:MOE_ROUNDS = "6"
cargo test --release --offline --locked --lib compare_short_windows -- --ignored --nocapture --test-threads=1
python tools/summarize_windows.py $env:MOE_SHORT_WINDOW_FILE --kernels --rounds $env:MOE_ROUNDS --cases $env:MOE_CASE
```

For greedy use `MOE_DRAFT=0` and `MOE_CASE=primes,log`. For screening set `MOE_ISOLATE=1`, set `MOE_ROUNDS=5` and add `--isolate` to the validator. Clear `MOE_COMPARE_KERNELS` before running earlier comparisons.
