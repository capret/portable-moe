# Qwen4 speculative verification on the Radeon RX 9070 XT

On 13 December 2026 we tested Qwen4-35B-A3B Q2_K with DFlash 2 in the native Rust engine on Windows using wgpu and Vulkan. We compared the [previous short-window release](amd-block-projections.md) with new Q8_0 projections. We also measured cooperative matrices separately to decide whether to use them for verification.

**The release uses direct reads from the existing GGUF weight buffers.** With `--short-windows`, pooled speculative decode rose **2.01%** from 189.98 to 193.81 tokens/s. All 18 timed speculative pairs favored the new kernels. The cooperative matrix candidates took longer in every isolated comparison.

## Full-model results

Each row gives median decode throughput and wall time from six alternating pairs. The comparison holds prompt processing, generation policy, cache size, placement and command recording fixed. DFlash 2 uses up to seven proposals with adaptive verification and the full draft vocabulary.

| Prompt | Draft | Previous (tok/s) | Packed (tok/s) | Change | Previous wall (ms) | Packed wall (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Primes | DFlash 2 | 225.42 | 231.40 | +2.65% | 276.06 | 272.92 |
| Receiving log | DFlash 2 | 114.10 | 115.33 | +1.08% | 1,543.98 | 1,533.42 |
| JSON squares | DFlash 2 | 301.25 | 311.10 | +3.27% | 851.63 | 831.69 |
| Primes | Off | 95.00 | 94.88 | −0.12% | 434.73 | 435.37 |
| Receiving log | Off | 97.18 | 97.42 | +0.25% | 1,709.93 | 1,706.32 |

Pooled greedy throughput measured 96.66 and 96.86 tokens/s. The one-token kernels are identical, so we treat this small difference as run-to-run variation. All 80 requests, including warmups and profiles, matched token IDs and EOS by prompt. At fixed draft settings, proposal counts, accepted tokens, verification widths, cache misses and expert transfer bytes matched.

Decode time includes the final GPU wait. The numerator counts generated tokens and EOS after subtracting the first prediction from prefill. Pooled rates use the sum of counts divided by the sum of times. Wall time includes tokenization, prefill, decode and cleanup. Model loading and HTTP are excluded. Each variant has one warmup and one separate GPU profile per prompt, both excluded from the timed sample.

[DFlash 2 trials](../data/amd-packed-dflash.csv) · [Greedy trials](../data/amd-packed-greedy.csv)

## Why cooperative matrices stayed experimental

The RX 9070 XT exposes a non-saturating 16 × 16 × 16 cooperative operation with FP16 inputs and FP32 accumulation through wgpu. Each verification batch has at most eight rows. The [matrix experiment](../../../src/qwen4/kernels/verify_matrix.wgsl) stages eight input rows and 32 output channels. The other eight input rows are zero. It tests 32, 64 and 128 input features per staging step. The kernel has to unpack Q8_0 weights and convert both operands to FP16 before multiplication.

The [GPU fixture](../../../src/qwen4/device/projection_tests.rs) loads four real checkpoint tensors, using a 32,768-channel shard for the head and deterministic inputs. It covers widths four through eight, including the nonzero draft offset. Timings are microseconds per dispatch, taking the median of seven measurements after warmup with six dispatches per measurement. The table shows the fastest matrix candidate for each listed case.

| Projection | Rows | Previous | Packed | Cooperative matrix |
| --- | ---: | ---: | ---: | ---: |
| QKV and gate | 4 | 38.800 | 30.407 | 127.533 |
| QKV and gate | 8 | 59.013 | 51.760 | 127.027 |
| Recurrent output | 8 | 21.947 | 16.300 | 220.153 |
| Attention query | 8 | 40.560 | 34.687 | 114.080 |
| Output head shard | 7 | 160.860 | 141.413 | 274.180 |
| Output head shard | 8 | 159.380 | 141.367 | 274.093 |

Across all 20 tensor and width combinations, the fastest matrix candidate took 1.70 to 16.55 times as long as the previous kernel. Relative L2 error ranged from 0.0273% to 0.0283%. No row changed its highest-scoring channel in this fixture. A single shard cannot establish full-vocabulary or full-model parity. We stopped the matrix experiment at this stage. The matrix paths for large prompt batches and grouped prompt experts are unchanged.

The packed FP32 path matched every tested value bit for bit. Both experiments checked that inactive rows retained their guard values. The four-row head uses the same kernel in both release variants, so any timing difference there is noise. [All 100 measurements](../data/amd-verification-matrix.csv)

## Release implementation

The [WGSL decoder](../../../src/qwen4/kernels/window.wgsl) indexes two consecutive 34-byte Q8_0 blocks as 17 words. Each lane reads the appropriate half-precision scale and extracts four signed weights. One workgroup scores two adjacent channels with the same activation reads. The input width is fixed at pipeline compilation, and the order of FP32 dot products and reductions stays the same.

The [Rust planner](../../../src/qwen4/device.rs) selects the 4,096-input kernel for 2,048 outputs and the 2,048-input kernel for even output counts of at least 8,192. Both handle four through eight rows. Vocabulary projections keep their earlier kernel at four rows. Smaller windows, other shapes, larger prompt tiles and the default mode keep their previous paths. These kernels require no new model pack, weight allocation, cooperative matrix feature or subgroup size. Only this AMD card has been measured.

## Reproduction

Run from the repository root with the Qwen4 GGUF and DFlash 2 installed. Unload other models first. The 40 profiled banks with 143 slots per layer on average use 12.19 GiB of host-visible memory. The full-model comparison uses FP16 prompt projections, matrix prompt experts and adaptive eviction. It resets logical residency and reuses no prompt prefix. The isolated matrix fixture needs a fresh process with the required matrix support and GPU timestamps.

```powershell
cargo test --release --offline --locked --lib -- --ignored --nocapture --test-threads=1 compare_verification_matrices window_projection_parity decode_fusion_parity journal_prefix_parity qwen4::shader_validation reduced_draft_head_matches_full_projection
$env:MOE_COMPARE_PACKED = "1"
$env:MOE_COMPARE_BLOCKS = "0"
$env:MOE_COMPARE_KERNELS = "0"
$env:MOE_COMPARE_RECORDING = "0"
$env:MOE_COMPARE_INLINE = "0"
$env:MOE_COMPARE_SCHEDULE = "0"
$env:MOE_COMPARE_DECODE_EXPERTS = "0"
$env:MOE_ISOLATE = "0"
$env:MOE_SHORT_WINDOW_FILE = "artifacts/results/packed-new.jsonl"
$env:MOE_CASE = "primes,log,json"
$env:MOE_DRAFT = "7"
$env:MOE_MAX_TOKENS = "256"
$env:MOE_GPU_LAYERS = "40"
$env:MOE_SLOTS = "143"
$env:MOE_ROUNDS = "6"
cargo test --release --offline --locked --lib compare_short_windows -- --ignored --nocapture --test-threads=1
python tools/summarize_windows.py $env:MOE_SHORT_WINDOW_FILE --packed --rounds $env:MOE_ROUNDS --cases $env:MOE_CASE
```

For greedy use a fresh output path, `MOE_DRAFT=0` and `MOE_CASE=primes,log`. Clear `MOE_COMPARE_PACKED` before running earlier comparisons.
