# Serving and KV cache settings

[Documentation](../README.md) / [Project](../../README.md)

## Context capacity

Choose **Automatic** or **Fixed size** in the native console’s **Load model** dialog. On the command line, both `native` and `console --native` accept `--context auto` or an exact count such as `--context 16384`. Omit the option for the existing 8K default. Auto takes the model, device memory budget, binding size, KV format, resident chats and expert capacity into account. The result can change at each load. Fixed sizes are useful for repeatable benchmarks. [Limits, memory estimates and tests](context.md)

## Continuous batching and dynamic KV

```powershell
cargo run --release --locked -- console --native --max-running auto --context auto --kv-cache f16 --start-unloaded
```

Choose **Concurrent requests** in **Load model**. Auto sizes the context first and adds up to eight simultaneous requests using the remaining GPU memory budget. Without memory telemetry it uses a single paged slot. Pick a fixed count from 2 to 8 for repeatable tests, or 1 for sequential execution (the CLI default). This selection is independent of the expert cache size set by `--slots`.

Load Qwen4, send a message in Chat A, then switch conversations and send another. All active slots share weights, expert storage, scratch and a dynamically growing attention pool. Every ready request gets an anchor row. Spare rows can verify speculative tokens. Inspect row usage and KV allocations under **Slots**, and draft reuse under **Requests**.

**Batched DFlash 2** groups fresh draft requests within each decode step. Enable DFlash with `--verify-window adaptive` and select a positive draft length in Chat. **Slots** shows the number of draft readbacks saved. **Requests** shows each chat's participation. [Radeon measurements](../benchmarks/radeon/amd-batched-dflash.md) · [Qwen4 comparison with Basalt](basalt-comparison.md)

**DFlash scoring** can pair compatible vocabulary projections and run the final selector on the GPU. In the native console use `--draft-head paired` or `--draft-head gpu`. GPU selection returned 56 bytes per draft block compared with 8,064 on the CPU path. It used 242.5 MiB more GPU memory and showed little change in throughput on the RX 9070 XT. Separate scoring with CPU selection remains the default. [Implementation, measurements and tests](../benchmarks/radeon/amd-draft-head.md)

[Elastic serving and Radeon tests](elastic-serving.md) cover three opt-in settings for the native console. With `--max-running auto`, use `--elastic-experts` to lend unused GPU attention capacity to experts or `--share-prefixes` to copy completed checkpoints between trusted chats that enable prompt caching. Shared prefixes can reveal cache activity to other callers. Keep sharing disabled for unrelated users. Experimental `--kv-cache int4` reduces the 8,192-token target pool to **95 MiB** and can change answers.

Run `portable-moe adapters` to enumerate Vulkan devices. Put `--adapter INDEX` **before** the command, for example `portable-moe --adapter 0 info`. Separate console processes on different ports can pin their own adapter. Each process loads its own weights and has independent sessions. A single request still uses one GPU.

**Target rows per step** accepts **Auto** (`--target-rows auto`) or a fixed limit from 8 through 32, subject to the device's capacity. Auto times the shared decode pass and tries 16 rows when multiple chats can use the extra guesses. It can end an expensive probe early when both latency and expert bytes per committed token increase. See **Slots → Adaptive verification** for its last decision. On the RX 9070 XT, Auto improved two- and four-chat counting by 5.3% and 6.7% with reduced-vocabulary DFlash. Trying 16 rows cost 3.9–5.9% on eight short prose chats, so the default stays at eight. [Adaptive target measurements](continuous.md#adaptive-target-rows-on-the-rx-9070-xt)

On the RX 9070 XT, Auto selected eight slots. Eight short greedy counting prompts completed in 2.72 seconds together versus 7.72 seconds in sequence on the same engine. Aggregate throughput rose from 82.87 to 235.43 output tokens/s. The per-chat rate fell as concurrency increased. [Memory policy, limitations, DFlash comparisons and repeatable measurements](continuous.md)

## KV cache precision

For longer prompts, set **Load model → Host KV budget (MiB)** or add `--kv-host-mib 256` to a native command. The [host-visible KV tier](host-kv.md) lets the GPU address overflow pages directly. The default is zero. Host-backed continuous pools can [migrate hot KV pages](kv-migration.md) between tiers during decode. With a fixed context this setting moves part of the capacity to host storage. With automatic sizing it can extend the context. It requires mappable storage buffers and can slow attention.

Set **Load model → KV cache precision** in the native console. [INT8 target KV](../benchmarks/radeon/amd-int8-kv.md) reduces a full 8,192-token attention pool from **210 MiB to 135 MiB** compared with FP16, including scales and sparse index keys. Use `--kv-cache int8` with `native` or `console --native`. This option works with continuous batching and automatic context sizing. It can change generated tokens. DFlash keeps FP16 rings.

Use `--kv-cache f16` on `native` or `console --native` to halve target and DFlash KV storage. The default is `--kv-cache f32`. At 8K with DFlash the two-chat console saves **340.08 MiB**. The recurrent state, sparse indexer and attention sums stay FP32. This setting is independent of `--prefill-kernel` and takes effect when the model loads. The console and JSON reports show the format and bytes per chat. [Radeon comparison, precision checks and reproduction](../benchmarks/radeon/amd-kv.md)

On the RX 9070 XT the new kernel raised median warm prefill on the 614-token receiving log from 903.92 to 1,155.22 tokens/s at a fixed 5,720 expert slots with DFlash 2. The native report field `delta_prompt_tokens` and **Requests** show how many new tokens used it. **Requests → Profile** includes recurrent stages when profiling is enabled. [DeltaNet measurements and parity checks](../benchmarks/radeon/amd-prompt-delta.md) · [Earlier attention and recurrent kernels](../benchmarks/radeon/amd-kernels.md)
