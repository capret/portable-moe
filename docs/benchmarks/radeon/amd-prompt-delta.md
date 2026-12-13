# Faster DeltaNet prefill on the RX 9070 XT

The [expert kernel and transfer comparison](amd-expert-pipeline.md) uses this DeltaNet implementation in both variants.

**Processing the 614-token receiving log took 148 ms less before the first prediction with a warm cache.** With DFlash 2, median prefill throughput rose from 903.92 to 1,155.22 tokens/s. The median time for the complete 112-token answer fell from 1.878 to 1.723 seconds, an 8.2% reduction. The speedup comes from reading the prompt. Single-token generation and speculative verification use the same kernels in both variants.

## Measurements

Windows, AMD Radeon RX 9070 XT 16 GB, 13 December 2026. The native Rust wgpu/Vulkan engine used the local Qwen4-35B-A3B Q2_K model, a 2,048-token context, FP16 dense prefill, [automatic routing](amd-matrix-routing.md), [matrix experts](amd-grouped-prefill.md), adaptive eviction and 40 packed banks. Both variants used a fixed 5,720-slot profiled cache. DFlash 2 used the full vocabulary, up to seven guesses and adaptive verification. The drafter remained loaded during greedy tests.

All numbers below are median prompt tokens per second from four timed rounds, alternating which kernel ran first. The cold request starts with an empty logical expert cache. The warm request repeats the prompt after generating the cold answer. Both process the entire input with no prefix reuse. The checkpoint stays loaded. Prefill includes the first prediction and excludes loading, tokenization and HTTP overhead.

| Prompt | Draft | Cold shared | Cold private | Change | Warm shared | Warm private | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 37, primes | DFlash 2 | 221.47 | 235.52 | +6.3% | 411.83 | 453.17 | +10.0% |
| 128, code recall | DFlash 2 | 399.35 | 440.94 | +10.4% | 726.08 | 877.41 | +20.8% |
| 257, code recall | DFlash 2 | 554.32 | 644.90 | +16.3% | 845.35 | 1,063.60 | +25.8% |
| 512, code recall | DFlash 2 | 770.49 | 963.23 | +25.0% | 954.94 | 1,230.58 | +28.9% |
| 614, receiving log | DFlash 2 | 774.58 | 961.66 | +24.2% | 903.92 | 1,155.22 | +27.8% |
| 614, receiving log | Off | 778.67 | 968.66 | +24.4% | 912.67 | 1,173.25 | +28.6% |
| 769, code recall | DFlash 2 | 839.26 | 1,085.98 | +29.4% | 985.37 | 1,284.31 | +30.3% |

[All 168 requests](../data/amd-prompt-delta-trials.csv) include 112 measured trials, 28 warm-ups and 28 separate profiles. The warm-ups and profiles were excluded from the medians. The 769-token case ends with a one-token chunk after the first 768 rows.

| Receiving log, DFlash 2 | Cold shared | Cold private | Warm shared | Warm private |
| --- | ---: | ---: | ---: | ---: |
| Prefill, ms | 792.68 | 638.48 | 679.27 | 531.50 |
| Decode, tok/s | 94.61 | 94.58 | 93.58 | 93.96 |
| Prefill plus decode, ms | 1,976.20 | 1,823.12 | 1,877.74 | 1,723.21 |
| Recurrent GPU stages, ms, single profile | 287.67 | 134.82 | 290.35 | 138.48 |

Total time is the median of per-request sums. Recurrent timing includes projections, convolution, normalization, DeltaNet and gating across the 30 recurrent layers. In the warm profile with private state, the routed experts and their fills took 212.53 ms, the largest remaining GPU stage. Both kernels filled 2,192 experts during warm prefill and read back 785,924 bytes including routing feedback. Both used zero per-layer routing readbacks.

## Implementation

Each [DeltaNet workgroup](../../../src/qwen4/kernels/delta.wgsl) owns 32 output channels of one head. Each invocation loads one column of the 128 × 128 state matrix, advances it through the prompt in order and writes the final state once. [The Rust generator](../../../src/qwen4/delta.rs) emits fixed indices so the driver can keep those 128 FP32 values in private registers. Actual register allocation depends on the driver. Workgroup memory holds the query and key vectors for up to four rows at a time. Each lane loads a contiguous vector of four features. The final group reads only the remaining tokens.

The shader keeps the dot products in order. In the first prototype, fusing the decay product with the residual subtraction changed the state. The finite-range clamp preserves a separate FP32 rounding step on the tested adapter. The update uses the same function as the original kernel and speculative journal. There is no additional persistent state, checkpoint conversion or vendor library.

Normal inference selects this kernel for prompt chunks of at least nine new tokens. The console shows the token count in **Requests**, also available as `delta_prompt_tokens` in the native report. **Requests → Profile** shows recurrent GPU time when profiling is enabled. The original workgroup-state shader stays in use for up to eight tokens, including decode and draft verification.

## Validation

The [isolated Vulkan test](../../../src/qwen4/mixer_tests.rs) starts both kernels from identical nonzero state, fills outputs with NaNs and checks every output and state word bit for bit. It tests 1, 8, 9, 10, 11, 37, 128, 614 and 768 rows. The one- and eight-row cases explicitly exercise the new shader below its normal selection threshold. On 614 rows, the isolated DeltaNet calculation took about 1.15 ms per layer versus 6.61 ms with shared state. This timing excludes all other recurrent work.

All matched generations agreed on token IDs, stopping behavior, expert fills, matrix work and draft acceptance counts. The log reported 119 grams for bin 17, all four retrieval prompts returned 583 and the primes were correct. The comparison covers one adapter, driver and checkpoint. FP32 contraction, register allocation and timing can differ on other devices.

## Reproduce

Unload competing models, keep the Q2_K shards and DFlash checkpoint installed, and choose fresh filenames. The control is available in the test build.

```powershell
cargo test --release --offline --locked --lib prompt_delta_parity -- --ignored --nocapture
$env:MOE_CASE = "log,primes,edge128,edge257,edge512,edge769"
$env:MOE_ROUNDS = "4"
$env:MOE_SLOTS = "143"
$env:MOE_MAX_TOKENS = "256"
$env:MOE_DRAFT = "7"
$env:MOE_DELTA_FILE = "artifacts/results/delta-dflash.jsonl"
cargo test --release --offline --locked --lib compare_prompt_delta -- --ignored --nocapture
$env:MOE_CASE = "log"
$env:MOE_DRAFT = "0"
$env:MOE_DELTA_FILE = "artifacts/results/delta-greedy.jsonl"
cargo test --release --offline --locked --lib compare_prompt_delta -- --ignored --nocapture
python tools/summarize_grouped_prefill.py --delta artifacts/results/delta-dflash.jsonl artifacts/results/delta-greedy.jsonl --csv artifacts/results/delta.csv
```
