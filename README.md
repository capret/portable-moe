# portable-moe

Run **Qwen4-35B-A3B Q2_K** locally in Rust on wgpu and Vulkan. The native engine loads GGUF weights, routes experts between host RAM and GPU memory, and serves concurrent chats through a local React console. A separate Burn and CubeCL example lets you test a single quantized expert without downloading the full model.

[Documentation](docs/README.md) · [Model setup](docs/guides/native.md) · [Console](docs/guides/console.md) · [Benchmarks](docs/benchmarks/README.md) · [Development](docs/guides/development.md)

See the [RTX 5090 comparison with llama.cpp and Basalt](docs/benchmarks/rtx-5090.md) for first-request timings and long-context accuracy, or the [RX 9070 XT results](docs/benchmarks/radeon/amd-tiered.md) for expert caching under a tighter memory budget.

## Quick start

Install stable Rust, a native linker and a Vulkan driver. Windows builds use the MSVC toolchain. Run the synthetic check first to verify the adapter and compare the GPU output with the CPU reference.

```sh
cargo run --release --locked -- info
cargo run --release --locked -- check
```

### Native Qwen4 generation

Install the Hugging Face CLI and download the three [pinned Q2_K shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11) into the project directory. Allow about 28 GB of disk space for the weights. Keep the files unchanged while the engine has them mapped.

```sh
hf download ggml-org/Qwen4-35B-A3B-GGUF --revision a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11 --include "Qwen4-35B-A3B-Q2_K-*.gguf" --local-dir artifacts/qwen4-q2k
cargo run --release --locked -- native --prompt "What is 17 + 25? Answer with just the number." --tokens 8
```

The native path supports greedy text generation with thinking disabled. It targets this specific checkpoint. Other GGUF architectures, multimodal input and tool calls are outside its current scope.

### Local console

Build the frontend with Node 24 and pnpm, then open [localhost:8744](http://127.0.0.1:8744). The console shows request timings, concurrent slots, expert selection and memory use.

```sh
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
cargo run --release --locked -- console --native --port 8744 --slots adaptive --max-running auto
```

## Tuning

| Goal | Starting point |
| --- | --- |
| Fit the model to the available GPU | [Adaptive VRAM budgeting and expert placement](docs/guides/caching.md) |
| Share KV memory across chats | [Continuous batching, context and KV precision](docs/guides/serving.md) |
| Try speculative decoding | [DFlash 2 setup and token verification](docs/guides/native.md#optional-dflash-2-decoding) |
| Check which kernels the adapter supports | [GPU features and profiling](docs/guides/kernels.md) |
| Compare engines and reproduce results | [Benchmark reports and trial data](docs/benchmarks/README.md) |

GPU memory requirements vary with context size, cache layout and optional kernels. Start with the default kernels. Select matrix acceleration only on a compatible adapter.

## Development

```sh
cargo fmt --check
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
python -m unittest discover -s tools
```

The [developer guide](docs/guides/development.md) maps the source tree and lists explicit hardware tests. Local weights, build products and raw request logs belong under ignored directories.

## License

[MIT](LICENSE). The [Bundled Basalt vocabulary](data/basalt/README.md) retains its upstream attribution and license. Model weights are downloaded separately and remain subject to their respective licenses.
