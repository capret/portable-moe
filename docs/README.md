# portable-moe documentation

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [Benchmarks](benchmarks/README.md)

The native engine runs [Qwen4](guides/native.md#native-qwen4-generation) and [Qwen3.5 or Qwen3.6](guides/native.md#qwen35-and-qwen36) 35B-A3B text models and [dense Qwen3.8-27B](guides/native.md#qwen38-27b) on one Vulkan device. Start with the [default kernels](guides/native.md#native-qwen4-generation), then enable optional paths one at a time. All commands assume the project root as the working directory.

## Run the model

| Goal | Guide |
| --- | --- |
| Check available models and planned architectures | [Native model coverage](guides/models.md) |
| Verify DeepSeek-V4.1-Flash on real weights | [40-block replay and incremental CPU and wgpu decoding](guides/deepseek.md) |
| Check the GPU with no model download | [Synthetic expert and Burn reference](guides/development.md#run) |
| Generate text, load a conversation or enable DFlash 2 | [Native inference](guides/native.md) |
| Chat locally and inspect requests | [Web console](guides/console.md) |
| Choose a context length, KV format and concurrency | [Serving settings](guides/serving.md) |
| Fit the model to VRAM and host RAM | [Expert placement](guides/caching.md) |
| Choose GPU kernels and measure latency | [Kernel support and profiling](guides/kernels.md) |

## Understand the engine

**From prompt to token.** The [execution overview](guides/kernels.md#execution-and-memory) follows a prompt through embedding, routing and generation. [GPU routing](guides/gpu-routing.md) explains where expert weights live. [Packed projections](guides/kernels.md#packed-expert-projections) show how the shaders consume compressed weights.

**Memory and scheduling.** The [context planner](guides/context.md) sizes the model state. [Continuous batching](guides/continuous.md) shares attention pages across requests. Optional extensions include [host-visible KV](guides/host-kv.md), [page migration](guides/kv-migration.md) and [lending unused VRAM to experts](guides/elastic-serving.md).

**Implementation.** The [developer guide](guides/development.md) maps the Rust, Burn, CubeCL and WGSL code and lists CPU and GPU checks. The [Basalt comparison](guides/basalt-comparison.md) covers which optimizations the engines share and where their designs differ.

## Measure performance

| Workload | Results | Setup |
| --- | --- | --- |
| Warmed generations on Windows | [Radeon RX 9070 XT](benchmarks/rx-9070-xt.md) | [Strata and llama.cpp](guides/measurements.md) |
| First requests and long prompts on Linux | [GeForce RTX 5090](benchmarks/rtx-5090.md) | [Benchmark protocol](benchmarks/cold.md) |
