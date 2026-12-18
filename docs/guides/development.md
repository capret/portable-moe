# Build, test and extend portable-moe

[Documentation](../README.md) · [Source map](#project-structure) · [Test commands](#development) · [GPU kernels](kernels.md)

## Run

Use the [quick start](../../README.md#quick-start) to install the build prerequisites. These commands exercise the GPU without downloading a checkpoint. The synthetic expert uses Burn tensors and a custom CubeCL projection kernel.

```sh
cargo run --release --locked -- adapters
cargo run --release --locked -- info
cargo run --release --locked -- check
cargo run --release --locked -- bench
```

`adapters` lists Vulkan device indices. `info` reports the selected device, memory information when available and optional shader features. To choose a device, put the index before the command, for example `cargo run --release --locked -- --adapter 0 check`.

| Command | Model width | Expert hidden width | Tokens per batch | What it checks |
| --- | ---: | ---: | --- | --- |
| `check` | 319 | 513 | 1 and 7 | Compares each packed INT4 output element with an FP64 CPU reference, including partial blocks. |
| `bench` | 1,024 | 1,536 | 1 and 32 | Checks and times both the packed kernel and a Burn FP32 implementation with weights expanded before timing. |

`bench` reports median and p95 latency in milliseconds over 25 calls after three warm-ups. Each call covers one expert forward pass from host dispatch through GPU synchronization. Inputs and weights are already on the device. The timer excludes weight uploads, initial shader compilation, CPU verification and output readback. For end-to-end inference rates, see the [Qwen4 benchmarks](../benchmarks/README.md).

## Single-expert Burn test

The single-expert test reads **real BF16 weights for layer 0, expert 0** from Qwen's pinned checkpoint. The extraction script retrieves just the index, shard headers and 6 MiB of tensor data. It verifies the byte ranges, dimensions and types. The Rust CLI repacks these weights into the local INT4 format and runs deterministic synthetic activations with batches of one and eight on the GPU. It reports expert latency and the maximum absolute difference from the FP64 computation on the same quantized weights. [Qwen configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)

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
| `src/gpu/buffer.rs` | Shared storage allocation and bind group helpers for native models |
| `src/gpu/linear.rs` | Weight residency, Burn tensor layout and CubeCL dispatch |
| `src/gpu/kernel.rs` | Packed dot products and portable workgroup reductions |
| `src/models.rs` | Model identity, tokenizer compatibility and supported geometry |
| `src/qwen/gguf.rs`, `gguf/dense.rs`, `tokenizer.rs` | Memory-mapped weights, K-quant conversion, embeddings and model-specific chat formatting |
| `src/qwen/dense.rs`, `dense/plan.rs`, `dense/graph.rs` | Qwen3.8-27B memory plan, validated tensor schedule and GPU command recording |
| `src/qwen/kernels/kquant.wgsl`, `hybrid.wgsl`, `select.wgsl` | Shared packed projections, recurrent normalization, rotary frequencies and GPU token selection |
| `src/qwen/qwen35_tests.rs`, `kernels/full_attention.wgsl` | Full attention and mixed expert checks for Qwen3.5 and Qwen3.6 |
| `src/qwen/device.rs`, `layer.rs`, `kernels/` | GPU resources, layer execution and WGSL compute shaders |
| `src/qwen/prefill.rs`, `kernels/tile.wgsl`, `kernels/prefill.wgsl`, `kernels/matrix.wgsl` | Projection eligibility, shared tile loading, portable and cooperative kernels |
| `src/qwen/expert_kernel.rs`, `kernels/expert_matrix.wgsl` | Grouped Q2_K, Q3_K and Q4_K cooperative expert kernels for prompt processing |
| `src/qwen/routing.rs`, `kernels/route.wgsl` | Packed expert banks, GPU routing, cache fills and verification |
| `src/qwen/cpu.rs`, `layer.rs` | CPU expert kernels and hybrid scheduling during decode |
| `src/qwen/embedding.rs`, `kernels/embedding.wgsl` | Packed target and draft inputs, batched expansion and CPU reference checks |
| `src/qwen/profile.rs`, `bench.rs`, `mixer_tests.rs`, `layer/timeline.rs` | Stage timers, grouped dispatch timestamps, controlled comparisons and shader parity tests |
| `src/qwen/cache.rs`, `generate.rs` | Expert routing and eviction, generation, verification and state reuse |
| `src/bin/portable-moe/` | CLI for the hardware probe, Burn checks, native inference and console |
| `tests/vulkan.rs` | Hardware parity tests for strided inputs, batch tails and odd matrix dimensions |
| `src/bin/portable-moe/console/`, `web/` | Loopback HTTP console, llama.cpp telemetry and browser interface |
| `tools/` | Weight preparation, reference servers, benchmark runners and validators |

The single-expert test's on-device weight format uses four 32-bit words and one FP32 scale per 32 weights. Each word stores eight nibbles from low to high. Code 8 represents zero. Blocks end at row boundaries. Aligned matrices use 0.625 bytes per weight including scales. This is a project-local integer format. Basalt NVFP4 packs use a different representation.

In the single-expert test, Burn owns the input/output tensors, activation and elementwise multiplication. The custom CubeCL kernel unpacks weights during each dot product and accumulates in FP32. It uses shared workgroup memory and can run without subgroup or matrix-core instructions. The executable selects native Vulkan through wgpu and uses CubeCL's WGSL compiler. The full native model uses direct wgpu dispatch for its packed GGUF formats.

## Development

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python -m unittest discover -s tools
cargo test --release --locked --test vulkan -- --ignored --nocapture
# Qwen3.8 packed rows need Vulkan. The second command also needs the pinned GGUF.
cargo test --release --locked --lib packed_dense_rows_match_host -- --ignored
cargo test --release --locked --lib qwen38_text -- --ignored
# Synthetic qwen35moe checks on Vulkan, no model download required.
cargo test --release --locked --lib -- full_attention_keeps_early_and_tail_keys mixed_down_matches_host --ignored --test-threads=1
# Run the test matching the downloaded checkpoint, qwen36_text or qwen35_text.
cargo test --release --locked --lib -- qwen36_text --ignored --test-threads=1
# With all three Qwen4 shards present, run the reference tests in a fresh process.
cargo test --release --locked --lib -- packed_prompt_matches_cpu window_projection_parity decode_fusion_parity shared_gate_router_parity stacked_qkv_parity sparse_attention_reference target_rope_positions --ignored --test-threads=1
```

The regular suite runs on the CPU. The explicit hardware suite prints the selected adapter and checks GPU results against the quantized CPU reference. Qwen4 has been tested on the [Radeon RX 9070 XT and GeForce RTX 5090](../benchmarks/README.md). Check [matrix parity](kernels.md#verify-cooperative-matrix-support) separately on each driver. Some ignored tests require a full expert cache, host-visible storage or a fresh device with specific optional features. Select them individually. Keep the lockfile with the project and run both suites when updating the paired Burn and CubeCL versions.
