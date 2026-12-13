# Multi-token projections for Qwen4 on AMD

This report covers the first set of block projections. The [subsequent packed Q8_0 comparison](amd-packed-verification.md) measures the additional changes in the current release. The original kernels remain available in the test harness.

We tested Qwen4-35B-A3B Q2_K on a Radeon RX 9070 XT 16 GB with Windows, wgpu and Vulkan on 13 December 2026. The baseline is the native Rust engine with [direct ranking and one-token DeltaNet](amd-direct-decode.md), grouped compute passes, advance command recording and the previous short-window kernels enabled. These measurements compare two versions of that engine on the same card.

## Release comparison

With DFlash 2 enabled, the selected kernels improved decode speed in **all 18 timed pairs**. Pooled throughput rose **5.22%**, from 180.62 to 190.05 tokens/s. Each row below gives the median of six alternating timed pairs. Wall times include tokenization, prefill, decode, buffer cleanup and the last GPU wait. They exclude model loading and HTTP.

| Prompt | Draft | Previous (tok/s) | Release (tok/s) | Change | Previous wall (ms) | Release wall (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Primes | DFlash 2 | 209.76 | 224.88 | +7.21% | 286.40 | 276.56 |
| Receiving log | DFlash 2 | 110.38 | 114.00 | +3.28% | 1,576.20 | 1,544.53 |
| JSON squares | DFlash 2 | 279.71 | 301.76 | +7.88% | 899.84 | 849.77 |
| Primes | Off | 95.24 | 95.19 | −0.05% | 434.03 | 434.14 |
| Receiving log | Off | 97.32 | 97.41 | +0.09% | 1,707.55 | 1,706.54 |

Greedy throughput was effectively unchanged at 96.86 versus 96.93 tokens/s pooled. Each variant won six of the twelve pairs. All 184 requests across screening and release runs produced identical token IDs and EOS by prompt. For each prompt and draft setting, verification widths, proposals, acceptances, cache misses and expert transfer bytes matched.

[Release DFlash 2 trials](../data/amd-block-projections-final-dflash.csv) · [Release greedy trials](../data/amd-block-projections-final-greedy.csv)

We also ran the standalone release executable with the 614-token receiving log and DFlash 2. It returned 119 grams for bin 17 and reproduced the baseline's 112 token IDs, EOS, verification widths, 63 accepted proposals, 1,863 decode cache misses and 46 steps recorded in advance.

Verification width helps explain the different gains. JSON accepted all 167 proposals and used 23 eight-row steps out of 24. The receiving log accepted 63 of 142 proposals, with 38 four-row steps, seven one-row steps and just four eight-row steps. It still benefited from the seven-row draft scorer. Median draft time for that prompt fell from 270.18 to 246.71 ms.

The decode rate counts output tokens plus EOS minus the first prediction from prefill, divided by decode time including the final GPU wait. Pooled rates use the sums of those counts and times across timed requests. Each series excludes the warmup and a separate GPU profile for each variant. Profiling disables grouped passes and advance recording.

## Which projections changed

The [dispatch planner](../../../src/qwen4/device.rs) selects eligible matrix shapes when it binds the existing weights. All paths require `--short-windows`. The release keeps the previous one-token path. Prompt tiles above eight rows keep their existing kernels.

- For five to eight rows, the [dense kernels](../../../src/qwen4/kernels/window.wgsl) share a decoded Q8_0 weight across both halves of the verification batch. For 4,096 inputs and 2,048 outputs, each workgroup computes one output channel. For 2,048 inputs with at least 8,192 outputs and an even output count, the group computes two adjacent channels with the same input activations. This includes the QKV projection and the vocabulary head. The head honors the draft input offset and writes only the requested rows.
- For two to eight rows, [hyperconnection up projections](../../../src/qwen4/kernels/subgroup.wgsl) with 256 inputs and 8,192 outputs use four groups of 16 lanes per workgroup. Shuffles reduce the partial sums within each group. This works with Q8_0 and BF16 on adapters that report supported 32- or 64-lane subgroups. Other adapters keep the earlier kernel. The dense kernels have no subgroup dependency.
- The existing GGUF and DFlash 2 files, cache capacity, verification policy and expert transfers stay the same. No extra copy of the model is needed. Performance on other adapters remains unmeasured.

## How the release was selected

The initial experiment rotated four variants across four timed rounds per prompt. The hyperconnection variant also included a one-row specialization. The table shows median decode tokens/s with DFlash 2.

| Prompt | Previous | Hyperconnection only | Dense only | Both |
| --- | ---: | ---: | ---: | ---: |
| Primes | 209.79 | 211.82 | 224.84 | 225.75 |
| Receiving log | 110.45 | 110.56 | 113.60 | 113.84 |
| JSON squares | 279.18 | 282.38 | 299.11 | 301.60 |

Dense projections accounted for most of the gain. With drafting off, the one-row hyperconnection kernel ran faster in isolation but lost 11 of 12 timed pairs in the full engine. Pooled greedy throughput fell from 96.93 to 96.59 tokens/s (−0.35%). We removed that specialization before the release comparison.

[Initial DFlash 2 trials](../data/amd-block-projections-dflash.csv) · [Initial greedy trials](../data/amd-block-projections-greedy.csv) · [Initial GPU timings](../data/amd-block-projections-kernels.csv)

## Correctness and GPU timings

The [projection fixture](../../../src/qwen4/mixer_tests.rs) uses seeded inputs and checkpoint weights, reshaping Q8_0 data to cover several projection sizes. It compares three paths across nine matrix configurations and all eight batch widths. All 72 cases matched the reference FP32 bits on this adapter. The test fills destinations with NaNs to detect missing stores and writes to inactive rows. It includes a nonzero input offset for the draft head. Other GPU tests cover shader validation, fused operations, recurrent state recovery and the reduced draft head.

Each entry below is the median of five GPU timestamp measurements after warmup. Each measurement covers six dispatches divided by six. Times are microseconds per dispatch. The [full timing data](../data/amd-block-projections-final-kernels.csv) label the historical reference `original`, the immediate baseline `prior` and the release `selected`.

| Matrix | Rows | Previous (µs) | Release (µs) |
| --- | ---: | ---: | ---: |
| Q8_0 256 × 8,192 | 4 | 14.11 | 10.13 |
| BF16 256 × 8,192 | 4 | 13.83 | 9.23 |
| Q8_0 2,048 × 12,288 | 8 | 68.63 | 59.05 |
| Q8_0 4,096 × 2,048 | 8 | 26.75 | 19.87 |
| Q8_0 2,048 × 32,768 head shard | 7 | 207.31 | 168.69 |
| Q8_0 2,048 × 32,768 head shard | 8 | 214.85 | 170.60 |

## Reproduction

The test uses 40 GPU routing layers, 143 slots per layer on average, a profiled layout, adaptive eviction, FP16 prompt projections and matrix prompt experts. The routing banks use 12.19 GiB of host-visible memory. DFlash 2 remains loaded for both modes. Drafted runs use up to seven proposals, adaptive verification and the full vocabulary. Each request starts with reset logical expert residency and no cached prompt prefix.

Run from the repository root with other full models unloaded. Use a fresh JSONL path for each comparison.

```powershell
cargo test --release --offline --locked --lib -- --ignored --nocapture --test-threads=1 window_projection_parity decode_fusion_parity journal_prefix_parity qwen4::shader_validation reduced_draft_head_matches_full_projection
$env:MOE_COMPARE_BLOCKS = "1"
$env:MOE_COMPARE_KERNELS = "0"
$env:MOE_COMPARE_RECORDING = "0"
$env:MOE_COMPARE_INLINE = "0"
$env:MOE_COMPARE_SCHEDULE = "0"
$env:MOE_COMPARE_DECODE_EXPERTS = "0"
$env:MOE_ISOLATE = "0"
$env:MOE_SHORT_WINDOW_FILE = "artifacts/results/projection-new.jsonl"
$env:MOE_CASE = "primes,log,json"
$env:MOE_DRAFT = "7"
$env:MOE_MAX_TOKENS = "256"
$env:MOE_GPU_LAYERS = "40"
$env:MOE_SLOTS = "143"
$env:MOE_ROUNDS = "6"
cargo test --release --offline --locked --lib compare_short_windows -- --ignored --nocapture --test-threads=1
python tools/summarize_windows.py $env:MOE_SHORT_WINDOW_FILE --blocks --rounds $env:MOE_ROUNDS --cases $env:MOE_CASE
```

For greedy decoding use `MOE_DRAFT=0` and `MOE_CASE=primes,log`. For a four-way comparison of the current kernels set `MOE_ISOLATE=1`, use four timed rounds and add `--isolate` to the validator. The removed one-row prototype only appears in the initial datasets. Clear `MOE_COMPARE_BLOCKS` before running earlier experiments.
