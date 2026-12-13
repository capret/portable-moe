# Batching DFlash 2 for concurrent Qwen4 chats

The native continuous scheduler can now compute several DFlash blocks with one GPU submission and one readback. Every chat keeps its own KV ring, anchor, conversation vocabulary and selector path. The target verifier still makes every token decision.

## Using the feature

In **Load model**, choose automatic concurrency or at least two slots. Select **DFlash requests → Batch ready chats**. A positive draft length in Chat enables DFlash. Choose **Draft separately** to run the comparison without changing target verification. **Slots** tracks multi-chat submissions and readbacks saved. **Requests** shows how many of a chat's calls were batched.

```powershell
cargo run --release --locked -- console --native --max-running auto --target-rows auto --context auto --verify-window adaptive --kv-cache f16 --start-unloaded
```

Add `--serial-drafts` to default to separate calls. The model load API accepts a boolean field `batch_drafts`. The scheduler automatically splits groups to fit the adapter's existing scratch space. Requests that can reuse prior guesses skip the fresh forward. There is no extra wait for another request. At full occupancy with the default eight target rows, every ready chat needs its anchor and there is no spare row for drafting. A 16-row target window permits a guess for each of eight chats.

## What runs together

1. The [scheduler](../../../src/qwen4/generate/continuous.rs) finds eligible slots and builds one eight-position block per chat. It skips paused drafters, anchor-only allocations and reusable suffixes.
2. The [draft model](../../../src/qwen4/draft.rs) runs the dense projections, normalizations and convolutions over the combined rows. The [WGSL kernels](../../../src/qwen4/kernels/draft.wgsl) restart convolutions at block boundaries and use the physical slot's segment for rotary positions and attention.
3. This experiment uses separate Q8_0 projections with the CPU selector. [Paired projection and GPU selection](amd-draft-head.md) are now optional. Each reduced vocabulary map is uploaded in command order. The same logit workspace is reused by staging the selector vectors and top-16 candidates into distinct readback ranges. The CPU walks each chat's seven positions independently.
4. The target decides which predictions to accept. Its shared row budget and each slot's rollback and prefix rules are unchanged.

The pool counters `batched_drafts` and `draft_batches` count only multi-chat calls and submissions. Their difference is the number of avoided draft readbacks. For example, 64 draft blocks in eight submissions save 56 readbacks. A run's `draft_ms` includes its equal share of multi-chat time, so summing across requests counts each shared call once. It does not measure how long each user waited.

## RX 9070 XT results

The repeatable result was fewer readbacks. Across the 30 timed pairs in each run, separate drafting used 3,338 readbacks and batching used 736, a reduction of 78.0%. Both suites passed token-by-token checks for 53,248 generated tokens in total, including warm-ups.

**The GPU was shared.** Windows samples during testing showed another process using up to 96% of the same GPU engine. The repeat began after that load dropped but it returned during the benchmark. A single-job CPU release build also overlapped part of the repeat. Treat throughput as a record of these runs. Small differences and large swings between runs need another measurement on an idle card before drawing conclusions.

Each speed is median aggregate output tokens/s from three measured trials. The percentage is the change relative to separate draft calls in the same run. Readbacks are the median number per group, shown as separate → batched. Run 1 and Run 2 are independent invocations. [All 160 trial records](../data/amd-batched-dflash-trials.csv) include warm-ups as trial zero and elapsed times in milliseconds.

| Workload | Chats | Target rows | Vocabulary | Separate 1 | Batched 1 | Change 1 | Separate 2 | Batched 2 | Change 2 | Readbacks |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose | 8 | 16 | Reduced | 75.52 | 67.69 | -10.4% | 75.99 | 68.04 | -10.5% | 279 → 45 |
| Prose | 8 | 16 | Full | 62.13 | 63.07 | +1.5% | 43.71 | 62.60 | +43.2% | 274 → 45 |
| Prose | 4 | 16 | Reduced | 58.75 | 59.85 | +1.9% | 39.79 | 41.62 | +4.6% | 143 → 37 |
| Prose | 2 | 8 | Reduced | 102.92 | 106.08 | +3.1% | 34.00 | 37.57 | +10.5% | 69 → 35 |
| Prose | 4 | 8 | Full | 116.16 | 123.22 | +6.1% | 42.27 | 44.83 | +6.1% | 140 → 44 |
| Counting | 8 | 16 | Reduced | 196.50 | 200.71 | +2.1% | 73.46 | 76.14 | +3.7% | 64 → 8 |
| Counting | 8 | 16 | Full | 188.60 | 193.20 | +2.4% | 68.39 | 73.72 | +7.8% | 64 → 8 |
| Counting | 4 | 16 | Reduced | 205.55 | 210.46 | +2.4% | 81.53 | 70.46 | -13.6% | 32 → 8 |
| Counting | 2 | 8 | Reduced | 196.81 | 200.49 | +1.9% | 68.58 | 68.47 | -0.2% | 16 → 8 |
| Counting | 4 | 8 | Full | 184.03 | 187.80 | +2.0% | 57.04 | 67.05 | +17.6% | 32 → 8 |

With four full-vocabulary prose chats and eight target rows, both runs improved by about 6%. Eight reduced-vocabulary prose chats at sixteen rows slowed by about 10% in both runs. For that workload try separate drafts or the eight-row target setting. The latter uses greedy target rows at full occupancy.

## Reproducing the test

```powershell
cargo test --release --offline --locked --lib batched_dflash -- --ignored --nocapture --test-threads=1
```

The [comparison](../../../src/qwen4/generate/continuous/gpu_tests/batched_draft.rs) uses a local Qwen4-35B-A3B Q2_K model, the RadixArk BF16 DFlash 2 checkpoint, an 8,192-token shared context, FP16 KV, 128 profiled expert slots per layer, adaptive eviction, 40 GPU routing layers, FP16 prefill, matrix prompt experts, short windows and adaptive verification of up to seven guesses per request. These benchmark settings require a matrix-capable Vulkan adapter. The grouping code uses standard wgpu operations. Physical testing covers only the Radeon RX 9070 XT.

Each case has one warm-up pair followed by three timed pairs in alternating order. Time includes admission, prompt processing, generation and release for 64 generated tokens per chat. Loading and HTTP are excluded. Both sides use the same continuous target passes, initial round-robin position, prompts and vocabulary settings. The tests compare per-chat call counts, proposals, acceptances and decode rows between modes and compare every output ID and stop decision to isolated greedy output. They also check that the shared KV pool releases its backing after each group.

A separate check compares all proposed IDs and selector confidences with solo proposals using out-of-order physical slots and mixed reduced and full vocabularies across 2, 3, 5 and 8 requests. This catches cross-chat contamination that target rejection might otherwise hide.

A live release console test loaded with automatic concurrency and target rows. The load API enabled batching over the separate-call CLI selection. Eight requests ran and two waited. Cancelling a queued request and one active request let the remaining queued job reuse slot 2 and answer `19 + 23` with `42` while seven other requests continued. Per-request counters accounted for all 14 batched blocks in four shared submissions. After cancellation and drain, the pool returned from 16 backed pages to zero.

The [Basalt comparison](../../guides/basalt-comparison.md) describes where the implementations differ.
