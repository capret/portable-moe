# GPU expert routing

[Documentation](../README.md) · [Cache settings](caching.md#optional-gpu-routing) · [Kernel requirements](kernels.md) · [Radeon results](../benchmarks/rx-9070-xt.md#configuration)

The default CPU scheduler reads the router's choices before it uploads missing experts. With `--gpu-route-layers N` the first N eligible layers can select experts, fill the cache and run the expert kernels without a CPU round trip at every layer.

## Storage

The [loader](../../src/qwen/routing.rs) packs a partially resident layer's 256 experts into a [252–312 MiB host-visible bank](caching.md#moving-expert-weights). A fully resident layer can use its GPU copy directly. [Tiered placement](caching.md#adaptive-vram-and-bounded-host-caching) fits as many GPU-routed layers as possible within the host cap. Layers outside that prefix use host scheduling.

On a discrete GPU, automatic sizing can defer host bank allocation when the memory budget covers all experts, future KV growth and the reserve. The normal allocation probe still touches the pools and rechecks the budget. If fewer experts fit, the loader builds the missing host banks for the final plan.

## Fully resident layers

Each expert ID is its own slot. Decode skips the eviction map upload and victim selection. The [resident prompt planner](../../src/qwen/kernels/resident_prompt.wgsl) counts assignments in blocks of 32 rows, computes the offsets for each expert, then writes the work list in token order. Both paths return routing feedback for the host counters. Partial layers still use the cache policy below.

## Decode and verification

1. Rust sends the inverse slot map and candidate slots for replacement. A [WGSL workgroup](../../src/qwen/kernels/route.wgsl) ranks 256 scores, breaks ties by expert ID and normalizes the top eight.
2. The router protects selected residents before assigning slots to misses. It copies packed weights only for the missing experts. The expert kernels consume the assigned slots.
3. The final prediction readback carries expert IDs and slot assignments. Rust checks the assignments against the eviction policy, updates the counters and invalidates affected cache mappings on a mismatch.

Speculative verification extends the same approach to several token rows. A cache too small for the window can require multiple waves or host scheduling. [Prompt routing](../../src/qwen/kernels/prompt_route.wgsl) groups larger batches by expert. See the [routing policy table](caching.md#optional-gpu-routing) for the automatic thresholds.

## Inspect a run

Use `--profile` or **Requests → Profile** in the console. Compare routing waits, expert misses, uploaded bytes and wall time. Fewer misses alone do not establish a speedup. When testing a new driver or kernel, compare the selected experts and output token IDs with the reference path.

```sh
cargo test --release --locked --lib gpu_window_matches_cpu_cache_and_weights -- --ignored --nocapture
cargo test --release --locked --lib tiered_routing_replay -- --ignored --nocapture
```

The tiered replay needs the [model shards](native.md), cooperative matrices and enough host memory for the test configuration.
