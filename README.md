# portable-moe

**How far can wgpu go for local LLM inference?** portable-moe is a Rust inference engine for quantized Qwen models, both mixture-of-experts and dense. It explores that question on AMD and NVIDIA GPUs. It runs the full model on a single Vulkan device, reads quantized GGUF weights directly and includes a local chat and monitoring console.

[Models](#supported-models) · [Quick start](#quick-start) · [Console](docs/guides/console.md) · [GPU kernels](docs/guides/kernels.md) · [Benchmarks](docs/benchmarks/README.md) · [Documentation](docs/README.md)

## Why wgpu?

A mixture-of-experts model makes a useful test of GPU portability. At each of Qwen4’s 40 layers, a token uses only eight of 256 routed experts. The hard part is getting the right weights to the GPU in time. On a 16 GB card, even the quantized checkpoint is larger than VRAM.

Rust schedules compute passes and memory transfers through **wgpu**. The [WGSL shaders](src/qwen/kernels/) read packed weights, route tokens and compute attention. The MoE runtime runs on both tested GPU families without requiring CUDA or ROCm. It selects kernels using the adapter’s features, subgroup sizes and memory limits.

[Burn and CubeCL](docs/guides/development.md#single-expert-burn-test) provide a smaller experiment you can run independently. Burn manages tensors and activations. A custom CubeCL kernel computes quantized projections. The full engine uses wgpu directly for control over buffer placement and dispatch order.

## Supported models

| Text model | GGUF checkpoint | Attention | Draft support |
| --- | --- | --- | --- |
| Qwen3.8-27B | [Q3_K_S, single file](docs/guides/native.md#qwen38-27b) | Full causal, dense FFN | Greedy CLI only |
| Qwen4-35B-A3B | [Q2_K, three shards](docs/guides/native.md#native-qwen4-generation) | Sparse index for long inputs | DFlash 2 or prompt lookup |
| Qwen3.6-35B-A3B | [Q2_K, single file](docs/guides/native.md#qwen35-and-qwen36) | Full causal | Prompt lookup |
| Qwen3.5-35B-A3B | [Q2_K, single file](docs/guides/native.md#qwen35-and-qwen36) | Full causal | Prompt lookup |

Pass a checkpoint file or directory to `native --dir`. The CLI selects the executor from GGUF metadata and defaults to Qwen4. The three MoE models also support `console --native --dir`. See [native model coverage](docs/guides/models.md) for the complete Basalt list and the [checkpoint guide](docs/guides/native.md) for file revisions and validation.

**DeepSeek-V4.1-Flash is in development.** The [40-block replay](docs/guides/deepseek.md) runs the full text backbone on real FP8 and FP4 weights. It shares compressed KV across blocks while allowing later blocks to select different positions. On an RX 9070 XT, the four-token replay matched an independent NumPy reference at FP32 precision in every block. The [incremental decoder](docs/guides/deepseek.md#incremental-decoding) accepts a saved replay or token IDs. CPU is the reference. The wgpu decoder keeps [attention projections, rotary transforms and residual updates](docs/guides/deepseek.md#attention-and-residual-streams) on the GPU alongside KV and [expert activations](docs/guides/deepseek.md#expert-execution). It [batches projections and reuses weights](docs/guides/deepseek.md#projection-batches-and-weight-reuse) within the adapter’s memory budget. On the same Radeon, a [paced run](docs/guides/deepseek.md#incremental-results) resumed the saved prompt and matched the CPU on all 258,560 logits over two predictions. This covers one new token through all 40 blocks. Longer generations and serving remain open.

## What works well

- **Models larger than VRAM.** The [MoE expert cache](docs/guides/caching.md) keeps frequently used weights on the GPU and fetches missing experts from RAM or mapped GGUF files. With enough VRAM, all 10,240 routed experts can stay on the device.
- **Automatic memory sizing.** Each MoE layer gets slots sized to its actual packed weights. The default planner checks GPU memory and per-buffer limits. The dense CLI reserves KV memory for the formatted prompt and requested output.
- **Different workloads on one engine.** [Cooperative matrices](docs/guides/kernels.md#cooperative-matrices-for-routed-experts) process groups of prompt tokens together. During generation, [packed kernels](docs/guides/kernels.md#packed-expert-projections) reuse compressed weights. Optional [DFlash 2](docs/guides/native.md#optional-dflash-2-decoding) lets Qwen4 verify several proposed tokens at once.
- **Visible performance costs.** The [React console](docs/guides/console.md) shows prompt and decode rates, expert routing, memory usage and the request queue. [Continuous batching](docs/guides/continuous.md) lets up to eight chats share the model and a paged KV cache.

## How fast is it?

| GPU and test | Greedy decode | DFlash 2 decode |
| --- | ---: | ---: |
| [RX 9070 XT · Windows](docs/benchmarks/rx-9070-xt.md) · warmed inventory lookup | 102.0 tokens/s | 131.6 tokens/s |
| [RTX 5090 · Linux](docs/benchmarks/rtx-5090.md) · first chat request | 147.0 tokens/s | 146.7 tokens/s |
| RTX 5090 · first JSON request | 148.1 tokens/s | 377.2 tokens/s |

These measurements use Qwen4-35B-A3B. The rows show how much speculation depends on the text. The Radeon numbers are medians of five timed requests. The GeForce numbers measure a first request after loading. The [platform reports](docs/benchmarks/README.md) include prompt processing, time to answer and competing engines on each machine.

## Where it falls short

- **Performance varies by workload.** On the RTX 5090 chat request, greedy portable-moe reached 147.0 tokens/s, compared with 136.3 for llama.cpp Vulkan, 184.6 for llama.cpp CUDA and 390.7 for Basalt. On the 50K lookup, portable-moe took 10.89 seconds to produce the first token and Basalt took 2.34 seconds. Basalt uses a different model pack and drafter. [Comparison details](docs/benchmarks/rtx-5090.md)
- **Memory placement matters.** Fetching experts from host memory can dominate generation. Larger contexts and more simultaneous chats also leave less VRAM for expert weights. [Sizing guide](docs/guides/serving.md)
- **Portability has a tested boundary.** The backend uses native Vulkan on Windows and Linux. Browser WebGPU, Metal and DirectX are unverified. The fastest paths require optional driver features. [Check your adapter](docs/guides/kernels.md#verify-cooperative-matrix-support)
- **Narrow model support.** The engine targets specific GGUF checkpoints, one GPU and greedy text generation with thinking disabled. It does not support sampling, images, tool calls or multi-GPU inference. Long-context accuracy depends on the task and KV precision.

## Quick start

Install stable Rust, a native linker and a Vulkan driver. On Windows use the Rust MSVC toolchain with the Visual Studio C++ build tools. Run these commands from the repository root.

### Check the GPU without downloading a model

```sh
cargo run --release --locked -- info
cargo run --release --locked -- check
```

`info` reports the selected adapter and its capabilities. `check` compares a synthetic quantized expert against a CPU reference. For a real Qwen4 expert, the [Burn example](docs/guides/development.md#single-expert-burn-test) needs about 6 MiB of weights.

### Native Qwen4 generation

Install the Hugging Face CLI and allow about 28 GB for the [three pinned shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11). Keep them unchanged while the engine has them mapped.

```sh
hf download ggml-org/Qwen4-35B-A3B-GGUF --revision a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11 --include "Qwen4-35B-A3B-Q2_K-*.gguf" --local-dir artifacts/qwen4-q2k
cargo run --release --locked -- native --prompt "What is 17 + 25? Answer with just the number." --tokens 8
```

The first run uses the default kernels. See [accelerated Vulkan inference](docs/guides/native.md#accelerated-vulkan-inference) for the optional matrix and subgroup paths.

For [dense Qwen3.8-27B](docs/guides/native.md#qwen38-27b), use `native --dir artifacts/qwen38-27b` with the Q3_K_S file. Its main weights must fit in GPU memory.

For Qwen3.5 or Qwen3.6, [download one matching GGUF](docs/guides/native.md#qwen35-and-qwen36) and select it at launch.

```sh
cargo run --release --locked -- native --dir artifacts/qwen36-q2k --prompt "What is 17 + 25? Answer with just the number." --tokens 8
```

### Local console

Install Node.js 24 and pnpm 12. After the server starts, open [localhost:8744](http://127.0.0.1:8744).

```sh
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
cargo run --release --locked -- console --native --port 8744 --slots adaptive --max-running auto --start-unloaded
```

Open the model menu and choose **Load model**. The [checkpoint picker](docs/guides/console.md#choose-a-checkpoint) lists supported files in the three standard model directories. Unload the active model before switching.

## Development

See the [source map and test commands](docs/guides/development.md), [kernel profiling guide](docs/guides/kernels.md#profiling) and [comparison with Basalt](docs/guides/basalt-comparison.md).

## License

[MIT](LICENSE). The [bundled Basalt vocabulary](data/basalt/README.md) retains its upstream attribution and license. Model weights are downloaded separately and remain subject to their respective licenses.
