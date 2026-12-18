# Elastic serving and expert storage

[Documentation](../README.md) · [Serving settings](serving.md) · [Expert placement](caching.md) · [Continuous batching](continuous.md)

Use [continuous batching](continuous.md) to share a context budget across chats. The following example starts unloaded so you can review memory settings first. Prepare the [model](native.md) and [console](console.md) before loading.

```powershell
pnpm --dir web build
cargo build --release --locked
.\target\release\portable-moe.exe adapters
.\target\release\portable-moe.exe --adapter 0 info
.\target\release\portable-moe.exe --adapter 0 console --native --max-running auto --target-rows auto --context auto --kv-cache f16 --start-unloaded
```

Use the index for your own device. Omitting `--adapter` keeps normal device selection. Explicit selection conflicts with `CUBECL_WGPU_DEFAULT_DEVICE` and fails if the index is unavailable. Burn, CubeCL, the native graph and the memory planner all use the same selected Vulkan device. Device indices can change between driver versions.

Separate worker processes can pin different adapters and listen on different `--port` values. Each needs memory for the model, routing banks and its own sessions. There is no shared request router, cross-device KV, peer transfer or model splitting.

## Controls and trade-offs

| Native console option | Behavior | When to use |
| --- | --- | --- |
| `--elastic-experts` | Lend unused GPU KV capacity to the expert cache. Off by default. | Repeated short requests with a large shared context and spare GPU pages. Inspect resize costs. |
| `--share-prefixes` | Copy a compatible idle checkpoint between named cache-enabled chats. Off by default. | A single trust group reusing a complete conversation prefix. |
| `--target-rows auto` | Compare eight and 16 rows using committed token rate, acceptance and expert traffic. | Mixed concurrent workloads. The default fixed limit is eight. |
| `--target-rows 8` through `32` | Request a fixed combined window, bounded by storage limits and eight rows per active slot. | Several simultaneous requests with accurate guesses. |
| `--kv-cache int4` | Store signed four-bit target keys and values with separate FP32 scales per 64 channels. Experimental. | A smaller attention pool when quality has been checked on the workload. |

Pool features require `--max-running auto` or a fixed value from two to eight. Choose settings before loading. The console exposes these in the load dialog and reports counters in **Slots** and **Requests**. The load API accepts `elastic_experts`, `share_prefixes`, `target_rows` and `kv_cache`. Omit the host-only `kv_migration` field for a GPU-only pool.

### Lending and reclamation

The [allocator](../../src/qwen/pages/elastic.rs) subtracts the greater of current GPU backing and the next power of two covering all reservations. It only expands at an empty GPU arena boundary and contracts before larger reservations are mapped. It accounts for old and replacement buffers coexisting, never lends host pages and keeps the original expert budget as a floor. A failed optional allocation suppresses further expansion. Compaction preserves the preferred survivors and rebinds the router. See `pool.elastic` for bonus slots, payload bytes copied, evictions and time spent resizing.

Growth and reclamation both move weights. Check bytes copied and time spent resizing alongside expert misses. Lending helps only if the extra capacity offsets these costs.

### Checkpoint copies

The [copy path](../../src/qwen/pages/prefix.rs) needs an exact match of the donor's entire processed token sequence, compatible expert settings and valid draft history when drafting. Active chats never donate. The destination receives separate pages and copies of recurrent state, sparse keys and draft rings. Additional reservations can evict an idle donor, in which case the prompt runs normally. No partial search inside a recurrent checkpoint is attempted. The copy consumes memory and can reveal prior cache activity through timing. Leave this disabled for unrelated users.

The `prefixes.bytes` counter is logical payload. Same-buffer copies also pass through scratch.

### Verification and traffic

The [controller](../../src/qwen/target_rows.rs) estimates bytes moved from the expert fill count times packed expert size. These are logical bytes per committed token, independent of PCIe hardware counters. If the probe has at least two samples, time per token is over 4% worse and traffic increased, it can skip the remaining probe steps. Higher transfer volume alone never ends a probe. See `adaptive_rows.last_trial` and `transfer_stops`. Auto never selects 24 or 32.

For fixed widths and the number of proposals each chat can use, see [wider verification](continuous.md#wider-verification).

### KV storage

| Target format | Bytes per token | 8,192 tokens | Bytes per 64-token page |
| --- | ---: | ---: | ---: |
| FP32 | 47,360 | 370 MiB | 3,031,040 |
| FP16 | 26,880 | 210 MiB | 1,720,320 |
| INT8 | 17,280 | 135 MiB | 1,105,920 |
| INT4 | 12,160 | 95 MiB | 778,240 |

Figures include ten target attention layers, scales and FP32 sparse index storage. They exclude private recurrent state, DFlash rings, model weights and temporary buffers. Both integer formats use FP16 DFlash rings. INT4 changes the KV precision only. Expert gate/up weights remain Q2_K and down projections remain Q4_K.

Validate the selected precision on prompts with known answers. Integer KV can change generated tokens even when the packing test passes.

## Reproduction

The following commands use the project's checkpoint locations. Build the release executable and fetch the expert slice as described in the [Burn example](development.md#single-expert-burn-test) before the adapter check. Run each GPU test in a fresh process with other inference servers unloaded. The first commands cover standard Vulkan. The accelerated tests require the matrix, FP16 and host-mapping capabilities described in the [kernel guide](kernels.md), plus the [DFlash checkpoint](native.md#optional-dflash-2-decoding).

```powershell
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
.\target\release\portable-moe.exe --adapter 0 qwen-expert
cargo test --release --locked --lib -- --ignored --nocapture --test-threads=1 packed_kv_roundtrip qsa_tests overlap_weights_and_activations gpu_window_matches_cpu_cache_and_weights
cargo test --release --locked --lib -- --ignored --nocapture --test-threads=1 portable_elastic continuous_portable_host_kv continuous_int4_host_kv wide_prompt_lookup
cargo test --release --locked --lib -- --ignored --nocapture --test-threads=1 checkpoint_copy extended_verification direct_overlap accelerated_elastic repeat_log_routing interleaved_log_routing resident_overlap interleaved_expert_parity
```
