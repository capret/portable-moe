# portable-moe

Run quantized Qwen text models on a single GPU with **Rust, wgpu and Vulkan**. Use the CLI for generation or open the local web console to chat, watch experts load and inspect each request.

The project explores how far the same WGSL kernels can go on AMD and NVIDIA hardware. On a 16 GB Radeon RX 9070 XT, the engine runs a 28 GB Qwen4 checkpoint by keeping part of the expert weights in system RAM. On a 32 GB GeForce RTX 5090, all 10,240 routed experts fit in VRAM. Neither setup requires CUDA or ROCm.

[Quick start](#quick-start) · [Supported models](#supported-models) · [Web console](#web-console) · [How it works](#how-it-works) · [Performance](#performance) · [Documentation](docs/README.md)

## Quick start

Install stable Rust, a native linker and a Vulkan driver. On Windows, use the MSVC Rust toolchain and the Visual Studio C++ build tools. Run the examples from the repository root.

### 1. Check your GPU

```sh
git clone https://github.com/capret/portable-moe.git
cd portable-moe
cargo run --release --locked -- info
cargo run --release --locked -- check
```

`info` prints the selected GPU and its capabilities. `check` runs a small synthetic expert and compares its output with an FP64 CPU reference. Neither command downloads weights. If you have multiple GPUs, run `cargo run --release --locked -- adapters` and place the index before the command, as in `cargo run --release --locked -- --adapter 0 info`.

For a small test with real weights, try the [6 MiB Burn and CubeCL example](docs/guides/development.md#single-expert-burn-test).

### 2. Generate text with Qwen4

Use the Hugging Face CLI (`hf`) to download the [three Q2_K shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11), about 28 GB in total. If you already have the files, skip the download and pass `--dir` to `native`. Leave the files unchanged while the engine has them mapped.

```sh
hf download ggml-org/Qwen4-35B-A3B-GGUF --revision a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11 --include "Qwen4-35B-A3B-Q2_K-*.gguf" --local-dir artifacts/qwen4-q2k
cargo run --release --locked -- native --prompt "What is 17 + 25? Answer with just the number." --tokens 8
```

The CLI prints a JSON report. Look for `"output": "42"` under `report`. This example uses the default kernels. For performance testing, [check matrix support](docs/guides/kernels.md#verify-cooperative-matrix-support) before enabling the [accelerated Vulkan settings](docs/guides/native.md#accelerated-vulkan-inference).

## Supported models

Follow a model link for the exact GGUF revision and launch command. The loader selects the runtime from checkpoint metadata. Keep one model per directory.

| Model | Download | Interface | Speculative decoding |
| --- | --- | --- | --- |
| [Qwen4-35B-A3B](docs/guides/native.md#native-qwen4-generation) | Q2_K · 28 GB across three files | CLI and console | Prompt lookup or [DFlash 2](docs/guides/native.md#optional-dflash-2-decoding) |
| [Qwen3.6-35B-A3B](docs/guides/native.md#qwen35-and-qwen36) | Q2_K · 13.5 GB | CLI and console | Prompt lookup |
| [Qwen3.5-35B-A3B](docs/guides/native.md#qwen35-and-qwen36) | Q2_K · 13.5 GB | CLI and console | Prompt lookup |
| [Qwen3.8-27B](docs/guides/native.md#qwen38-27b) | Q3_K_S · 12.74 GB | CLI only | None |

Download sizes describe files on disk. The three mixture-of-experts (MoE) models can stream experts from host memory. Dense Qwen3.8 needs its main weights and request state to fit in VRAM. See [model coverage and memory requirements](docs/guides/models.md).

## Web console

With an MoE checkpoint in place, install Node.js 24 and pnpm 12, then build the React interface and start the Rust server.

```sh
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
cargo run --release --locked -- console --native --port 8744 --max-running auto --start-unloaded
```

Open [127.0.0.1:8744](http://127.0.0.1:8744), choose **Load model** from the model menu and select a checkpoint. When it shows **Ready**, send a message in **Chat**. Watch expert activity in **Console** and open **Requests** for timings, cache misses and draft acceptance.

The [console guide](docs/guides/console.md) covers custom checkpoint paths, the local HTTP API and monitoring a separate llama.cpp server.

## How it works

Qwen4 selects eight of 256 routed experts at each of 40 layers for every token. Which eight it needs changes as it generates text. That makes the cost of moving weights just as important to measure as the cost of multiplying matrices.

- **Weight placement.** Rust maps the GGUF files and [sizes the expert cache](docs/guides/caching.md) using each layer’s packed weight sizes and the device’s memory limits. Missing experts come from RAM or the mapped files. Larger contexts and more simultaneous requests leave less room for cached experts.
- **GPU execution.** The full engine uses wgpu directly to schedule transfers and dispatch [WGSL kernels](src/qwen/kernels/). Packed projections read quantized weights on the GPU. Optional [cooperative matrix kernels](docs/guides/kernels.md) process groups of prompt tokens on supported drivers.
- **Serving.** [Continuous batching](docs/guides/continuous.md) lets up to eight active chats share weights and a paged key/value (KV) cache. The default context is 8,192 tokens including the template, history and reply. [Automatic sizing](docs/guides/serving.md) budgets context before concurrency.

The [standalone expert implementation](docs/guides/development.md#single-expert-burn-test) uses **Burn** for tensors and activations and **CubeCL** for custom INT4 projections. It lets you test an individual expert against the CPU reference without loading a full model.

## Performance

These Qwen4-35B-A3B results use the configurations in the linked reports. Compare the two decode modes **within each row**. The Radeon tests measure warmed requests on Windows. The GeForce tests measure the first request after loading on Linux.

| GPU and workload | Greedy decode | DFlash 2 decode |
| --- | ---: | ---: |
| [RX 9070 XT](docs/benchmarks/rx-9070-xt.md) · inventory lookup, median of five | 102.0 tokens/s | 131.6 tokens/s |
| [RTX 5090](docs/benchmarks/rtx-5090.md) · chat | 147.0 tokens/s | 146.7 tokens/s |
| RTX 5090 · JSON | 148.1 tokens/s | 377.2 tokens/s |
| RTX 5090 · prose | 144.8 tokens/s | 136.9 tokens/s |

DFlash 2 cut the time to finish the JSON answer from **1.501 s to 0.571 s**, while prose slowed down. For long inputs, prompt processing can dominate. On the 50K lookup, the first token took 10.89 s with greedy portable-moe and 2.34 s with Basalt. Basalt used its own NVFP4 pack, chat template and drafter.

See the [platform reports](docs/benchmarks/README.md) for answer checks, full timings and comparisons with llama.cpp, Strata and Basalt.

## Current limits

- The engine supports greedy text generation with thinking disabled on one GPU. Sampling, image input, tool calls and multi-GPU inference are unsupported.
- Native Vulkan has been tested on Windows and Linux. Browser WebGPU, Metal and DirectX remain unverified.
- Host transfers can limit decode speed. Long-context accuracy depends on the task and [KV precision](docs/guides/serving.md#kv-cache-precision).

## Development

[Build and test](docs/guides/development.md) · [Source map](docs/guides/development.md#project-structure) · [Profile GPU kernels](docs/guides/kernels.md#profiling) · [Compare the design with Basalt](docs/guides/basalt-comparison.md)

## License

[MIT](LICENSE). The [bundled Basalt vocabulary](data/basalt/README.md) retains its upstream attribution and license. Downloaded model weights are subject to their respective licenses.
