# Automatic KV page migration

Qwen4 can use [host-visible KV](host-kv.md) to increase context capacity. When a retained prefix occupies GPU pages, the next chat may read most of its attention data from host memory. Automatic migration can move the active chat's frequently read pages back to the GPU while preserving the retained prefix.

## Controls

- **Load model** → choose **Auto** or at least two running requests, set **Host KV budget (MiB)** above zero, then set **KV page migration** to **Auto** or **Off · Fixed placement**. Unload before changing the setting.
- Host KV defaults to zero. Migration defaults to Auto when a host-backed continuous pool is available. GPU-only and sequential sessions do not migrate. Automatic concurrency can fall back to a single session.
- The native console accepts `--no-kv-migration`. For the API, send e.g. `{"load":true,"max_running":"auto","kv_host_mib":32,"kv_migration":true}` to `POST /api/model`. Omit the migration field when using one slot or zero host budget.
- In Rust, `Engine::set_kv_migration(bool)` changes policy between requests on a continuous engine. Changing the policy resets sampling and counters. It leaves existing page locations intact.

This uses the same wgpu features as host KV. It needs mappable storage and four storage bindings. Host buffer placement depends on the driver. The migration policy uses no vendor IDs or fixed VRAM sizes. It does not adjust the memory budgets, change KV precision or evict experts.

## How it works

1. Once the pool has grown beyond the GPU tier, the [scheduler](../../src/qwen4/generate/continuous.rs) samples one committed input row per decoding chat every eight target steps, starting with the first eligible step. Speculative guesses do not contribute to the sample.
2. Dense attention visits every visible position. For sparse attention the [QSA shader](../../src/qwen4/kernels/qsa.wgsl) records one in 16 of the selected four-token groups in each of ten layers. It rotates the offset across layers and rounds. The 320 page IDs return alongside ordinary target results, with no extra readback fence. The final partial group is always counted.
3. The [migration policy](../../src/qwen4/pages/migration.rs) retains three quarters of each page's previous score and adds estimated reads. Each round can promote two host pages. Free GPU pages come first. Otherwise a promotion needs more than 1.5 times the victim score plus 64. Idle prefixes count as zero, live prefill chunks are protected and recently moved active pages have a three-round cooldown.
4. After verification and trimming, the GPU copies the entire 64-token page across all ten layers, including FP32 sparse keys. Swaps reuse the finished logits buffer as scratch, one layer at a time. The queue orders page table writes after those copies and before the next pass. The logical page, session ownership and reservation stay unchanged.

## Monitoring

**Slots** and `GET /api/state` show migration activity. `native.kv_migration` is the requested preference. `native.pool.migration` is present with counters only while the policy is active. Counters are cumulative since load or the most recent policy reset.

| Field | Meaning |
| --- | --- |
| `rounds` | Sampled decode steps across the pool |
| `sparse_rows`, `feedback_bytes` | Sparse anchors and their added readback payload, 1,280 bytes each |
| `promotions`, `demotions` | Host-to-GPU and GPU-to-host pages. Promotion to free space needs no demotion. |
| `transfer_bytes` | Page payload in both directions, excluding the GPU scratch copy and sample feedback |
| `last_gpu_fraction` | Estimated share of the latest sampled target KV reads already on GPU before movement. Null before sampling. This excludes index scans and is not a hardware traffic measurement. |

## Radeon RX 9070 XT results

Native Qwen4-35B-A3B Q2_K, Vulkan, INT8 target KV, 8,192 positions, 119 MiB host budget, 1,024 GPU positions and 112 profiled expert slots. The test uses matrix experts, FP16 projections, greedy decoding and no DFlash. This intentionally small GPU tier tests contention with an idle chat. Keep the default host budget of zero if the working set fits on the GPU.

A retained chat filled all 16 GPU pages. A different 2,693-token prompt produced 96 tokens. The original chat then reused all 1,018 cached tokens and returned `583` again. Both generated token sequences matched the fixed-placement reference in every run. The test released all pages before starting the next run on the same engine.

| Trial | Placement | Prefill ms | Decode ms | Decode tok/s |
| --- | --- | ---: | ---: | ---: |
| 0 (warm-up) | Fixed | 2578.9 | 1857.9 | 51.13 |
| 1 (warm-up) | Auto | 2436.0 | 1608.9 | 59.05 |
| 2 | Auto | 2424.4 | 1655.4 | 57.39 |
| 3 | Fixed | 2412.8 | 1642.0 | 57.85 |
| 4 | Fixed | 2411.0 | 1600.8 | 59.34 |
| 5 | Auto | 2408.5 | 1587.2 | 59.85 |
| 6 | Auto | 2379.1 | 1585.5 | 59.92 |
| 7 | Fixed | 2407.9 | 1600.2 | 59.37 |

The first trial of each policy warmed the engine. Median decode over the other three was **59.34 tok/s fixed** and **59.85 tok/s Auto**. The ranges overlap. This workload shows correct placement and reuse, with no conclusive speed gain. Prefill produces the first token, leaving 95 timed decode tokens per trial.

Each Auto trial promoted and demoted 16 pages, moving 33.75 MiB in total. Twelve sparse samples added 15 KiB to readback. The last estimated GPU share was 44.0% for the active chat, up from an initial layout entirely on host. Fixed placement does not collect samples.

The standard wgpu kernels also passed a separate fixed-versus-Auto comparison for both FP16 and FP32. This used 4,096 positions, 1,024 GPU positions and 32 expert slots. The 48 generated tokens matched exactly within each format. Both runs reused the 1,018-token chat, with 12 promotions and 12 demotions each. Transfer totals were 39.375 MiB for FP16 and 69.375 MiB for FP32. These were correctness checks without timed repetitions.

A repeat of the INT8 sequence passed all token and page checks while the release console was compiling. Its measurements are excluded from the table because of the concurrent build.

### DFlash console check

The release console used an 8,192-token INT8 pool with only six GPU pages, 129 MiB of host budget, DFlash 2 and automatic target rows. The test started with `--no-kv-migration` and enabled migration through the load API. With eight active chats and two queued, cancellation released a slot and the queued arithmetic request answered `42` while seven peers continued. Cancelling the remaining work released all GPU and host page backing.

Next, a 2,267-token prompt retrieved `583` and retained its prefix. Another long chat generated 96 tokens. By then the pool reported four promotions, four demotions and 8,847,360 bytes moved. Resuming the first chat reused 2,270 tokens and returned `583` again. The model unloaded cleanly.

## Reproducing the tests

Use the [local model](native.md) and run each command separately in a fresh process. The matched INT8 benchmark needs cooperative matrices. The floating-point and split-cache checks use the standard kernels.

```powershell
cargo test --release --locked --offline --lib --jobs 1 -- --ignored --nocapture --test-threads=1 matched_host_migration
cargo test --release --locked --offline --lib --jobs 1 -- --ignored --nocapture --test-threads=1 portable_float_migration
cargo test --release --locked --offline --lib --jobs 1 -- --ignored --nocapture --test-threads=1 continuous_portable_host_kv qsa_tests packed_kv_roundtrip mixer_parity
```
