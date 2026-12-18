# Automatic KV page migration

[Documentation](../README.md) · [Host-visible KV](host-kv.md) · [Continuous batching](continuous.md) · [Context sizing](context.md)

Qwen4 can use [host-visible KV](host-kv.md) to increase context capacity. When a retained prefix occupies GPU pages, the next chat may read most of its attention data from host memory. Automatic migration can move the active chat's frequently read pages back to the GPU while preserving the retained prefix.

This setting applies to Qwen4. Full-attention Qwen3.5 and Qwen3.6 use fixed placement for host KV pages.

## Controls

- **Load model** → choose **Auto** or at least two running requests, set **Host KV budget (MiB)** above zero, then set **KV page migration** to **Auto** or **Off · Fixed placement**. Unload before changing the setting.
- Host KV defaults to zero. Migration defaults to Auto when a host-backed continuous pool is available. GPU-only and sequential sessions do not migrate. Automatic concurrency can select a single paged slot.
- The native console accepts `--no-kv-migration`. For the API, send e.g. `{"load":true,"max_running":"auto","kv_host_mib":32,"kv_migration":true}` to `POST /api/model`. Omit the migration field in sequential mode or with zero host budget.
- In Rust, `Engine::set_kv_migration(bool)` changes policy between requests on a continuous engine. Changing the policy resets sampling and counters. It leaves existing page locations intact.

This uses the same wgpu features as host KV. It needs mappable storage and four storage bindings. Host buffer placement depends on the driver. The migration policy uses no vendor IDs or fixed VRAM sizes. It does not adjust the memory budgets, change KV precision or evict experts.

## How it works

1. Once the pool has grown beyond the GPU tier, the [scheduler](../../src/qwen/generate/continuous.rs) samples one committed input row per decoding chat every eight target steps, starting with the first eligible step. Speculative guesses do not contribute to the sample.
2. Dense attention visits every visible position. For sparse attention the [QSA shader](../../src/qwen/kernels/qsa.wgsl) records one in 16 of the selected four-token groups in each of ten layers. It rotates the offset across layers and rounds. The 320 page IDs return alongside ordinary target results, with no extra readback fence. The final partial group is always counted.
3. The [migration policy](../../src/qwen/pages/migration.rs) retains three quarters of each page's previous score and adds estimated reads. Each round can promote two host pages. Free GPU pages come first. Otherwise a promotion needs more than 1.5 times the victim score plus 64. Idle prefixes count as zero, live prefill chunks are protected and recently moved active pages have a three-round cooldown.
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

## Reproducing the tests

Use the [local model](native.md) and run each command separately in a fresh process. The matched INT8 benchmark needs cooperative matrices. The floating-point and split-cache checks use the standard kernels.

```powershell
cargo test --release --locked --offline --lib --jobs 1 -- --ignored --nocapture --test-threads=1 matched_host_migration
cargo test --release --locked --offline --lib --jobs 1 -- --ignored --nocapture --test-threads=1 portable_float_migration
cargo test --release --locked --offline --lib --jobs 1 -- --ignored --nocapture --test-threads=1 continuous_portable_host_kv qsa_tests packed_kv_roundtrip mixer_parity
```
