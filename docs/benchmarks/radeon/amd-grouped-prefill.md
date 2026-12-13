# Grouped Qwen4 prefill on the Radeon RX 9070 XT

This report compares two host schedulers. The [GPU scheduling follow-up](amd-matrix-routing.md) keeps the faster matrix kernels and removes the per-layer routing readbacks on long prompts.

**The 614-token receiving log reached the first prediction 211 ms sooner with a warm expert cache.** Median model time for the full 112-token answer fell from 2.101 to 1.891 seconds with DFlash 2. Decode stayed close to 94 tokens/s. The improvement came from processing the prompt.

## Measurements

On 13 December 2026, we compared the [previous matrix kernel](amd-expert-matrix.md) with the grouped kernel and scheduling changes in the native Rust engine on Windows, wgpu/Vulkan, RX 9070 XT 16 GB, Qwen4-35B-A3B Q2_K. All tests used a fixed 5,720-slot expert cache. The rates below are median prompt tokens per second. The primes task is a short control that skips the new path.

| Prompt | Draft | Cold previous | Cold grouped | Change | Warm previous | Warm grouped | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 37 tokens, primes | DFlash 2 | 222.15 | 222.18 | +0.0% | 408.05 | 410.52 | +0.6% |
| 128 tokens, code recall | DFlash 2 | 346.30 | 396.63 | +14.5% | 576.24 | 725.77 | +25.9% |
| 257 tokens, code recall | DFlash 2 | 464.17 | 554.43 | +19.4% | 652.87 | 847.09 | +29.7% |
| 614 tokens, receiving log | DFlash 2 | 579.18 | 721.10 | +24.5% | 673.01 | 875.66 | +30.1% |
| 614 tokens, receiving log | Off | 582.63 | 727.59 | +24.9% | 681.40 | 888.13 | +30.3% |
| 769 tokens, code recall | DFlash 2 | 597.26 | 806.25 | +35.0% | 606.76 | 982.70 | +62.0% |

For each variant the engine reset logical expert residency, processed a cold request, then repeated that request with the weights left in cache. Prefix reuse was disabled. The checkpoint stayed loaded. Four timed rounds alternated which variant ran first. Round zero warmed the pipelines, and round five collected profiling counters. Both are excluded from the medians. Prefill includes the first prediction and excludes model loading, tokenization and HTTP overhead. Full model times are medians of the individual prefill plus decode times. [All 144 requests, including 96 timed trials](../data/amd-grouped-prefill-trials.csv)

| Receiving log, warm | Previous | Grouped |
| --- | ---: | ---: |
| DFlash 2 prefill | 912.31 ms | 701.19 ms |
| DFlash 2 decode | 94.29 tok/s | 94.16 tok/s |
| DFlash 2 full model time | 2,100.83 ms | 1,890.67 ms |
| Greedy prefill | 901.09 ms | 691.34 ms |
| Greedy decode | 76.36 tok/s | 76.26 tok/s |
| Greedy full model time | 2,367.65 ms | 2,160.05 ms |

In the warm DFlash log profile, routed expert GPU time fell from 323.20 to 157.94 ms. Both versions transferred 2,801,270,784 bytes of prompt expert weights. Of 13,515 matrix tiles, 11,178 ran in 5,589 pairs. On the 769-token prompt the old padding limit left only 1,588 warm tiles on the matrix path. Reusing scratch space allowed 16,256 tiles, including 7,246 pairs. These timings come from individual diagnostic runs. The comparison measures the combined changes.

[Strata's earlier automatic-cache run](amd-strata.md) remains faster on log prefill at 1,510.80 tok/s. It used HIP, 6,669 slots and different inference settings. The results here isolate changes inside portable-moe at a fixed capacity.

## Correctness and scope

All 144 requests matched the reference token IDs and end-of-sequence behavior for their prompt, including between greedy and DFlash 2 on the log. The log answer reported 119 grams for bin 17. The other checks required the eight primes in order and the exact code 583. The isolated GPU test compared six experts each from layers 0, 21 and 39, including padded and inactive rows. The new and previous matrix kernels matched bit for bit in that test. The maximum relative L2 error against the standard kernel was approximately 0.000621.

These results cover one GPU and five prompts. Matrix arithmetic can change the answer relative to the standard kernel, especially for waves that previously exceeded the padding limit. The portable default remains `--expert-kernel standard`. Use `--expert-kernel matrix` on a compatible device. The console's **Requests** view reports the number of tile pairs alongside the total tile count. Each pair counts as two tiles.

## What changed

- **Expert groups.** The old kernel processed up to 16 assignments for a single slot with a 16 × 32 output tile. The new kernel processes two consecutive tiles for the same expert together. For 32 assignments and 32 output features, 128 invocations share the unpacked Q2_K gate and up weights or Q4_K down weights. A single leftover tile uses 64 invocations. The reduction now stages 16 input features per step, down from 64. Both kernels retain FP16 inputs and FP32 accumulation. Experts with fewer than eight assignments in the wave use the standard scalar kernel.
- **Routing.** For host-planned, GPU-computed chunks of 64 or more rows, one GPU pass gathers every row's 256 router scores. A single contiguous copy per layer replaces one copy per token per layer. The log still requires 40 routing waits and 25,149,444 bytes of total readback, including the first prediction. Top-eight selection and eviction policy are unchanged.
- **Scheduling.** After receiving the scores, the host queues the shared expert's independent projections. The GPU can execute them while the CPU selects the routed experts and assigns slots. Combining the top-eight results waits for both paths. This also applies to host-planned prefill with standard experts. An experiment submitting the weight copies separately ahead of job packing did not improve prefill, so the engine still submits weight copies with their wave.
- **Scratch space.** Padded job descriptors now use the first row of the output head's scratch buffer, after the score readback and before logits are produced. The GPU planner keeps its feedback above that row. Scalar jobs stay below the captured DFlash features. The worst case fits without increasing the size of the scratch buffer or reducing expert capacity. The old path switched an entire wave to scalar math when padding would have overlapped DFlash features. Removing that fallback can change rounding on large prompts.

## Reproduce

Use the installed Qwen4 Q2_K shards and DFlash 2 checkpoint. Unload competing models. The paired benchmark uses one fixed 5,720-slot pool (143 per layer on average, profiled layout), 40 GPU routing layers, adaptive eviction, FP16 dense prefill, automatic prompt routing, matrix prompt experts and a 2,048-token context. The drafter stays loaded for both modes. DFlash uses the full vocabulary and an adaptive verification window with up to seven guesses.

Run from the project root and choose fresh output paths. The release library uses the optimized implementation. The comparison builds the earlier matrix shape and scheduling path only for tests.

```powershell
$env:MOE_ROUNDS = "4"
$env:MOE_SLOTS = "143"
$env:MOE_CASE = "edge769,log,primes,edge128,edge257"
$env:MOE_DRAFT = "7"
$env:MOE_GROUPED_FILE = "artifacts/results/group-dflash.jsonl"
cargo test --release --locked --lib compare_grouped_prefill -- --ignored --nocapture

$env:MOE_CASE = "log"
$env:MOE_DRAFT = "0"
$env:MOE_GROUPED_FILE = "artifacts/results/group-greedy.jsonl"
cargo test --release --locked --lib compare_grouped_prefill -- --ignored --nocapture

python tools/summarize_grouped_prefill.py artifacts/results/group-dflash.jsonl artifacts/results/group-greedy.jsonl --csv artifacts/results/group.csv
cargo test --release --locked --lib matrix_expert_parity -- --ignored --nocapture
```
