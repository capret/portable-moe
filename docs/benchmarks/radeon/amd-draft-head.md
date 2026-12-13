# Qwen4 draft scoring on the RX 9070 XT

DFlash 2 scores seven positions per fresh block. The engine can group the output projections and top-16 reductions for two chats, then choose a candidate path either on the CPU or on the GPU. Keep the default for general use. GPU selection reduced the data returned to the host by **99.31% per block**, but end-to-end throughput differed by less than 0.4% from the default on each of the four final workloads. The GPU codebooks cost 242.5 MiB of additional device storage.

## Choosing a mode

In **Load model → DFlash scoring**, choose one of these options. The same names are accepted by `--draft-head` on the native CLI and native console and as `draft_head` in `POST /api/model`. The CLI option enables DFlash. Select a positive draft length in Chat to send proposals.

| Setting | Output projection | Final path | Host bytes per draft block |
| --- | --- | --- | ---: |
| `separate` (default) | One block at a time | CPU | 8,064 |
| `paired` | Two compatible blocks together | CPU | 8,064 |
| `gpu` | Two compatible blocks together | GPU when available | 56 with GPU selection |

These settings are independent of [batching the five DFlash layers](amd-batched-dflash.md). Pairing needs two adjacent fresh blocks in one submission, matching full or reduced vocabulary modes and a 16-row workspace. An odd block, a mismatch or a narrower workspace uses a separate projection. GPU selection can still run on that block. A target limit of eight rows can use a larger allocated workspace, but eight chats consuming all eight target rows have no spare rows for drafting.

```powershell
cargo run --release --locked -- console --native --max-running auto --target-rows auto --context auto --kv-cache f16 --verify-window adaptive --draft-head gpu --start-unloaded
```

**Slots** shows the active selector, paired head count and total draft readback size. In the API, compare `native.draft_head` with `native.active_draft_head`. The latter is null when unloaded. Continuous counters are `native.pool.draft_head_pairs` and `native.pool.draft_readback_bytes`.

## Implementation

- The [full head](../../../src/qwen4/kernels/draft_head.wgsl) schedules adjacent workgroups for two chats using the same two Q8_0 columns. It shares the original packed projection arithmetic. Full and reduced modes each dispatch the top-16 merge over 14 positions, preserving separate results.
- For two [reduced heads](../../../src/qwen4/draft_vocab.rs), the host merges both sorted token lists. Two membership bits above the 18-bit token ID identify the chats allowed to use each token. Each weight row is read once for both blocks. The first [candidate reduction](../../../src/qwen4/kernels/draft.wgsl) masks private tokens before ranking. The two lists can have different lengths. Draft KV rings, anchors and selector history remain private.
- The [GPU path](../../../src/qwen4/draft/scoring.rs) follows the seven positions sequentially within a workgroup. Sixteen lanes score the candidates in parallel at each position. The host receives seven ID and confidence pairs. The CPU path receives seven 256-element selector vectors and seven sets of 16 score and ID pairs. Both paths use a single readback for a group and leave final token decisions to Qwen4.
- Each BF16 selector codebook needs a 121.25 MiB storage binding. The engine checks binding limits, known available memory, planned KV and expert allocations, and the configured reserve. Unsupported bindings or insufficient capacity fall back to CPU selection. The original host codebooks remain available. No second logit buffer or duplicate output head is required.

## Measurements

The table shows median aggregate output tokens per second and median total draft time in milliseconds. Each mode ran once to warm up and three times in rotating order. The final column shows median paired projections and fresh logical draft blocks. Each pair covers two blocks.

| Task | Chats | Target rows | Vocabulary | Separate tok/s | Paired tok/s | GPU tok/s | Separate ms | Paired ms | GPU ms | Pairs / blocks |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Counting | 4 | 16 | Full | 165.71 | 166.05 | 165.52 | 73.2 | 70.1 | 70.7 | 10 / 20 |
| Counting | 4 | 16 | Reduced | 172.83 | 172.61 | 172.33 | 39.1 | 38.9 | 39.5 | 10 / 20 |
| Prose | 4 | 8 | Full | 115.40 | 115.72 | 115.78 | 302.3 | 292.5 | 293.9 | 36 / 81 |
| Prose | 8 | 16 | Reduced | 132.01 | 130.15 | 132.23 | 323.6 | 321.2 | 323.8 | 81 / 171 |

The [trial records](../data/amd-draft-head-trials.csv) include three sweeps, 48 groups each. Run 1 overlapped a build and one trial took 23 seconds under memory pressure. Run 2 repeated the original single-column design without a competing build. It slowed full-vocabulary counting and prose by 2.2% and 4.6% with GPU selection. Run 3, shown above, uses the revised two-column full head. Trial zero is a warm-up. Model load and HTTP are excluded. Timing includes admission, prefill, generation and release. The comparison kept both codebooks resident for all three modes to hold memory use constant.

All 28,800 generated tokens across the three sweeps matched isolated greedy results and stop decisions. Each matched set also agreed on calls, proposals, accepted drafts and target rows. Direct tests on out-of-order slots and mixed vocabularies checked the draft IDs before target verification. Paired CPU selection required exact confidences. The GPU test allowed an absolute confidence difference below 0.0001. These checks cover the tested prompts and adapter only.

A GPU isolation test gave each chat its own private highest-scoring token and put a nonfinite score in the other chat's private entry. Neither invalid entry reached the selector. In a release console test, eight active requests and two queued requests produced 11 paired projections across 27 logical draft calls. The pool reported 1,512 readback bytes, exactly 56 per block. A queued request replaced a cancelled request in slot 2, returned `42` for `19 + 23`, and the pool released all backed pages after the queue drained.

## Reproduction

The [sweep](../../../src/qwen4/generate/continuous/gpu_tests/batched_draft.rs) uses the local Q2_K GGUF and BF16 DFlash 2 weights, 8,192 shared tokens, eight available slots, FP16 KV, 128 profiled expert slots per layer, 40 GPU routing layers, adaptive eviction, FP16 prefill, matrix prompt experts, short windows and a seven-guess limit with adaptive verification. Chats produce 40 tokens each. The scoring kernels use standard WGSL. The sweep's prefill settings require cooperative matrices.

```powershell
cargo test --release --locked --lib draft_head_sweep -- --ignored --nocapture --test-threads=1
cargo test --locked --lib paired_map_gpu_isolation -- --ignored --nocapture
```
