# Build, test and extend portable-moe

[Documentation](../README.md) / [Project](../../README.md)

## Run

Install the stable Rust toolchain and a Vulkan-capable graphics driver. On Windows, use the Rust MSVC toolchain with the Visual Studio C++ build tools. The `check` and `bench` commands generate deterministic synthetic weights locally.

```sh
cargo run --release --locked -- info
cargo run --release --locked -- check
cargo run --release --locked -- bench
```

`check` compares every output element to a CPU reference that accumulates in FP64. `bench` also runs an ordinary Burn FP32 implementation with the same weights expanded before timing. Both use a model width of 1024 and an expert hidden width of 1536 in the benchmark. The batches contain 1 and 32 tokens assigned to one expert.

Each timing covers one complete expert forward pass, from host dispatch through GPU synchronization. Inputs and weights are already on the device. After correctness checks and three warm-ups, the CLI reports the median and p95 over 25 calls. Weight upload, initial shader compilation, CPU verification, and output readback are outside the timed section. The unit is milliseconds per expert call.

## Single-expert Burn test

The native test reads **real BF16 weights for layer 0, expert 0** from Qwen's pinned checkpoint. The extraction script retrieves just the index, shard headers and 6 MiB of tensor data. It verifies the byte ranges, dimensions and types. The Rust CLI repacks these weights into the local INT4 format and runs deterministic synthetic activations with batches of one and eight on the GPU. It reports expert latency and the maximum absolute difference from the FP64 computation on the same quantized weights. [Qwen configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)

```powershell
python tools/fetch_qwen_expert.py
cargo run --release --locked -- qwen-expert
```

## Library

```rust
use burn_tensor::TensorData;
use portable_moe::{Expert, Q4Matrix, Result};
use portable_moe::gpu::{Gpu, TokenTensor};

fn two_token_example() -> Result<TokenTensor> {
    let gate = Q4Matrix::quantize(1, 2, &[0.5, -1.0])?;
    let up = Q4Matrix::quantize(1, 2, &[0.25, 0.75])?;
    let down = Q4Matrix::quantize(2, 1, &[1.0, -0.5])?;
    let gpu = Gpu::open();
    let expert = gpu.upload(&Expert::new(gate, up, down)?)?;
    let input = TensorData::new(vec![1.0, 0.0, 0.0, 1.0], [2, 2]);
    expert.forward(TokenTensor::from_data(input, gpu.device()))
}
```

## Project structure

| Path | Responsibility |
| --- | --- |
| `src/quant.rs` | Symmetric INT4 encoding, block scales and CPU unpacking |
| `src/expert.rs` | Projection shape validation and independent FP64 reference |
| `src/gpu/mod.rs` | Vulkan device selection and the public Burn expert layer |
| `src/gpu/linear.rs` | Weight residency, Burn tensor layout and CubeCL dispatch |
| `src/gpu/kernel.rs` | Packed dot products and portable workgroup reductions |
| `src/qwen4/gguf.rs`, `tokenizer.rs` | Memory-mapped shards, embeddings and byte-level tokenization |
| `src/qwen4/device.rs`, `layer.rs`, `kernels/` | GPU resources, layer execution and WGSL compute shaders |
| `src/qwen4/prefill.rs`, `kernels/tile.wgsl`, `kernels/prefill.wgsl`, `kernels/matrix.wgsl` | Projection eligibility, shared tile loading, portable and cooperative kernels |
| `src/qwen4/expert_kernel.rs`, `kernels/expert_matrix.wgsl` | Grouped Q2_K and Q4_K cooperative expert kernels for prompt processing |
| `src/qwen4/routing.rs`, `kernels/route.wgsl` | Packed expert banks, GPU routing, cache fills and verification |
| `src/qwen4/cpu.rs`, `layer.rs` | CPU expert kernels and hybrid scheduling during decode |
| `src/qwen4/profile.rs`, `bench.rs`, `mixer_tests.rs` | Stage timers, GPU timestamps, controlled comparisons and shader parity tests |
| `src/qwen4/cache.rs`, `generate.rs` | Expert routing and eviction, generation, verification and state reuse |
| `src/bin/portable-moe/` | Hardware probe, correctness check and benchmark with dense Burn comparison |
| `tests/vulkan.rs` | Hardware parity tests for strided inputs, batch tails and odd matrix dimensions |
| `src/bin/portable-moe/console/`, `web/` | Loopback HTTP console, llama.cpp telemetry and browser interface |
| `tools/` | Extract the pinned Qwen expert and launch the full-model reference server |

The single-expert test's on-device weight format uses four 32-bit words and one FP32 scale per 32 weights. Each word stores eight nibbles from low to high. Code 8 represents zero. Blocks end at row boundaries. Aligned matrices use 0.625 bytes per weight including scales. This is a project-local integer format. Basalt NVFP4 packs use a different representation.

In the single-expert test, Burn owns the input/output tensors, activation and elementwise multiplication. The custom CubeCL kernel unpacks weights during each dot product and accumulates in FP32. It uses shared workgroup memory and can run without subgroup or matrix-core instructions. The executable selects native Vulkan through wgpu and uses CubeCL's WGSL compiler. The full native model uses direct wgpu dispatch for its packed GGUF formats.

## Development

```sh
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo test --release --locked --test vulkan -- --ignored --nocapture
# With all three shards present and other models unloaded
cargo test --release --locked --lib qwen4 -- --ignored --test-threads=1 --nocapture
```

The regular suite runs on the CPU. The explicit hardware suite prints the selected adapter and checks GPU results against the quantized CPU reference. Hardware validation for this milestone used an AMD Radeon RX 9070 XT on Windows 11. Keep the lockfile with the project and run both suites when updating the paired Burn and CubeCL versions.
