# portable-moe documentation

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [Model coverage](guides/models.md) · [Benchmarks](benchmarks/README.md)

Run commands from the repository root. Start with the default kernels on one Vulkan GPU. Once you have a correct answer, change one setting at a time and compare the same prompt.

## Run a model

| I want to… | Start here |
| --- | --- |
| Test the GPU before downloading a checkpoint | [Synthetic expert](guides/development.md#run) or [one real Qwen4 expert, 6 MiB](guides/development.md#single-expert-burn-test) |
| Choose a compatible GGUF | [Supported models and memory requirements](guides/models.md) |
| Generate text from the CLI | [Qwen4](guides/native.md#native-qwen4-generation) · [Qwen3.5 and Qwen3.6](guides/native.md#qwen35-and-qwen36) · [Dense Qwen3.8](guides/native.md#qwen38-27b) |
| Monitor generation or switch models | [Web console](guides/console.md) · [Local API](guides/console.md#local-api) |
| Run several conversations | [Serving settings](guides/serving.md) · [Continuous batching](guides/continuous.md) |

## Tune a workload

Start in **Requests** in the native console, or [save a CLI run](guides/native.md#save-and-inspect-a-run) with `native --output artifacts/run.json`. Use a fresh filename for each run.

| Observation | What to inspect |
| --- | --- |
| The model runs out of GPU memory | Check the [context budget](guides/context.md), [KV precision](guides/serving.md#kv-cache-precision) and [expert cache size](guides/caching.md#adaptive-vram-and-bounded-host-caching). `--slots` controls experts per layer. `--max-running` controls simultaneous requests. |
| Long prompts delay the first token | Measure [prefill stages](guides/kernels.md#profiling) and verify [cooperative matrix support](guides/kernels.md#verify-cooperative-matrix-support) before trying [accelerated inference](guides/native.md#accelerated-vulkan-inference). |
| Generation slows down after the first token | Check [expert misses and bytes transferred](guides/caching.md#adaptive-expert-residency). Compare [GPU routing](guides/gpu-routing.md) with the default CPU scheduler. |
| Drafting costs more than it saves | Compare greedy output with [Qwen4 DFlash 2](guides/native.md#optional-dflash-2-decoding) on the same input. Check accepted proposals and time to finish. |
| Concurrent chats compete for memory | Inspect [the shared KV pool](guides/continuous.md#pool-and-scheduling-rules). Evaluate [host-visible pages](guides/host-kv.md), [Qwen4 page migration](guides/kv-migration.md) or [lending unused space to experts](guides/elastic-serving.md). |

## Measure performance

| Platform | What was measured | Reproduce |
| --- | --- | --- |
| [RX 9070 XT on Windows](benchmarks/rx-9070-xt.md) | Warmed requests with partial expert residency | [Set up Strata and llama.cpp](guides/measurements.md) · [Run the test](benchmarks/rx-9070-xt.md#reproduce) |
| [RTX 5090 on Linux](benchmarks/rtx-5090.md) | First requests with all experts in VRAM, including retrieval up to 200K tokens | [Timing protocol](benchmarks/cold.md) · [Run the test](benchmarks/rtx-5090.md#reproduce) |

The [benchmark index](benchmarks/README.md) explains the timers, answer checks and raw data. The [Basalt comparison](guides/basalt-comparison.md) covers differences in model formats, routing, scheduling and speculation.

## Work on the engine

- Follow a token through [embedding, routing and generation](guides/kernels.md#execution-and-memory).
- See how [packed projections](guides/kernels.md#packed-expert-projections) use quantized expert weights.
- Find the relevant Rust, WGSL, Burn or CubeCL code in the [source map](guides/development.md#project-structure), then run the [CPU and GPU tests](guides/development.md#development).
