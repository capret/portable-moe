# Serving and KV cache settings

[Documentation](../README.md) · [Web console](console.md) · [Expert placement](caching.md) · [Continuous batching](continuous.md)

For the native MoE console, start with the defaults and adjust the setting that matches your workload. The command in the [README](../../README.md#web-console) opts into automatic concurrency.

| Setting | Default | What it controls |
| --- | --- | --- |
| `--context` | `8192` | Token budget including chat history and reply. Active chats share it in continuous mode. |
| `--max-running` | `1` | Number of requests that can generate at once |
| `--slots` | `adaptive` | Expert cache capacity per layer |
| `--kv-cache` | `f32` | Precision of cached attention keys and values |
| `--kv-host-mib` | `0` | Host memory available for overflow KV pages |

## Context capacity

Choose **Automatic** or **Fixed size** in the native console’s **Load model** dialog. On the command line, both `native` and `console --native` accept `--context auto` or an exact count such as `--context 16384`. Omit the option for the 8,192-token default. Auto takes the model, device memory budget, binding size, KV format, resident chats and expert capacity into account. The result can change at each load. Fixed sizes are useful for repeatable benchmarks. [Limits, memory estimates and tests](context.md)

## Continuous batching and dynamic KV

```powershell
cargo run --release --locked -- console --native --max-running auto --context auto --kv-cache f16 --start-unloaded
```

Choose **Concurrent requests** in **Load model**. Auto sizes the context first and adds up to eight simultaneous requests using the remaining GPU memory budget. Without memory telemetry it uses a single paged slot. Pick a fixed count from 2 to 8 for repeatable tests, or 1 for sequential execution (the CLI default). This selection is independent of the expert cache size set by `--slots`.

Load Qwen4, send a message in Chat A, then switch conversations and send another. All active slots share weights, expert storage, scratch and a dynamically growing attention pool. Every ready request gets an anchor row. Spare rows can verify speculative tokens. Inspect row usage and KV allocations under **Slots**, and draft reuse under **Requests**.

**Batched DFlash 2** groups fresh draft requests within each decode step. Enable DFlash with `--verify-window adaptive` and select a positive draft length in Chat. **Slots** shows the number of draft readbacks saved. **Requests** shows each chat's participation. [Scheduling](continuous.md#batched-dflash) · [Qwen4 comparison with Basalt](basalt-comparison.md)

**DFlash scoring** can pair compatible vocabulary projections and run the final selector on the GPU. In the native console use `--draft-head paired` or `--draft-head gpu`. The GPU selector uses extra VRAM to reduce host readbacks. Separate scoring with CPU selection remains the default. [Scoring implementation](../../src/qwen/draft/scoring.rs)

[Elastic serving options](elastic-serving.md) cover three opt-in settings for the native console. With `--max-running auto`, use `--elastic-experts` to lend unused GPU attention capacity to experts or `--share-prefixes` to copy completed checkpoints between trusted chats that enable prompt caching. Shared prefixes can reveal cache activity to other callers. Keep sharing disabled for unrelated users. Experimental `--kv-cache int4` reduces the 8,192-token target pool to **95 MiB** and can change answers.

Run `portable-moe adapters` to enumerate Vulkan devices. Put `--adapter INDEX` **before** the command, for example `portable-moe --adapter 0 info`. Separate console processes on different ports can pin their own adapter. Each process loads its own weights and has independent sessions. A single request still uses one GPU.

**Target rows per step** accepts **Auto** (`--target-rows auto`) or a fixed limit from 8 through 32, subject to the device's capacity. Auto times the shared decode pass and tries 16 rows when multiple chats can use the extra guesses. It can end an expensive probe early when both latency and expert bytes per committed token increase. See **Slots → Adaptive verification** for its last decision. [How Auto chooses a row limit](continuous.md#how-auto-chooses-a-row-limit)

Increasing concurrency can improve aggregate throughput at the expense of the rate each chat receives. Check [pool limits](continuous.md#pool-and-scheduling-rules) and run the [concurrency tests](continuous.md#reproducing-the-tests) for your workload.

## KV cache precision

For longer prompts, set **Load model → Host KV budget (MiB)** or add `--kv-host-mib 256` to a native command. The [host-visible KV tier](host-kv.md) lets the GPU address overflow pages directly. The default is zero. Host-backed continuous pools can [migrate hot KV pages](kv-migration.md) between tiers during decode. With a fixed context this setting moves part of the capacity to host storage. With automatic sizing it can extend the context. It requires mappable storage buffers and can slow attention.

Set **Load model → KV cache precision** in the native console. [INT8 target KV](elastic-serving.md#kv-storage) reduces a full 8,192-token attention pool from **210 MiB to 135 MiB** compared with FP16, including scales and sparse index keys. Use `--kv-cache int8` with `native` or `console --native`. This option works with continuous batching and automatic context sizing. It can change generated tokens. DFlash keeps FP16 rings.

Use `--kv-cache f16` on `native` or `console --native` to halve target and DFlash KV storage. The default is `--kv-cache f32`. At 8K with DFlash the two-chat console saves **340.08 MiB**. The recurrent state, sparse indexer and attention sums stay FP32. This setting is independent of `--prefill-kernel` and takes effect when the model loads. The console and JSON reports show the format and bytes per chat. See [context planning](context.md) for memory estimates.
