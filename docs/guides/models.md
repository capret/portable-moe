# Native model coverage

[Documentation](../README.md) · [Download and run](native.md) · [Console model picker](console.md#choose-a-checkpoint)

## Verified checkpoints

Each linked checkpoint has generated text on Vulkan. Use the specified file or complete shard set. The same family can have several GGUF variants with incompatible tensor layouts or quantization. The loader reads GGUF metadata and validates the expected shapes and types.

| Checkpoint | Example directory | Execution | Supported interface |
| --- | --- | --- | --- |
| [Qwen4-35B-A3B Q2_K](native.md#native-qwen4-generation) | `artifacts/qwen4-q2k` | 40 MoE layers, recurrent state and sparse attention for long prompts | CLI, console, prompt lookup and optional DFlash 2 |
| [Qwen3.6-35B-A3B Q2_K](native.md#qwen35-and-qwen36) | `artifacts/qwen36-q2k` | Gated DeltaNet, full causal attention and mixed Q2_K/Q3_K experts | CLI, console and prompt lookup |
| [Qwen3.5-35B-A3B Q2_K](native.md#qwen35-and-qwen36) | `artifacts/qwen35-q2k` | Shares the `qwen35moe` runtime with Qwen3.6 | CLI, console and prompt lookup |
| [Qwen3.8-27B Q3_K_S](native.md#qwen38-27b) | `artifacts/qwen38-27b` | 48 gated DeltaNet layers and 16 causal attention layers with dense feed-forward networks | CLI, single greedy request |

`native` defaults to Qwen4. Pass `--dir` with a file or directory to select a different checkpoint. The [native console](console.md) discovers the three MoE directories at startup and loads one model at a time. All four models use greedy text generation with thinking disabled.

## Plan memory before downloading

- **Qwen4** takes about 28 GB on disk. The [16 GB Radeon run](../benchmarks/rx-9070-xt.md#configuration) kept five complete expert banks in VRAM and the other 35 in system RAM. The [32 GB GeForce run](../benchmarks/rtx-5090.md) kept all experts in VRAM. Both used the same GGUF shards. The optional [DFlash 2 weights](native.md#optional-dflash-2-decoding) add about 790 MB to the download.
- **Qwen3.5 and Qwen3.6** each take about 13.5 GB on disk. At 64 uniform expert slots per layer, the expert cache alone uses 2,650 MiB. The loader expands some dense matrices to Q8_0, so the file size cannot predict total VRAM use.
- **Qwen3.8-27B** takes 12.74 GB on disk. The dense executor needs about 10.97 GiB of packed GPU weights, 150 MiB of recurrent state and 128 KiB per allocated KV position, plus scratch buffers and temporary uploads. Expert cache settings do not apply.

For MoE models, [expert placement](caching.md) and [context and concurrency](serving.md) share the available GPU budget. Leave room for the driver and other applications. The [Radeon validation](native.md#radeon-validation) covers short functional checks. Model metadata alone cannot establish long-context accuracy.

## Planned architectures

These families from [Basalt’s model list](https://github.com/jesdga95/basalt#models) and [model guides](https://github.com/jesdga95/basalt/blob/main/docs/models/index.md) are outside the current native runtime.

| Family | Work needed |
| --- | --- |
| Gemma 4 | Sliding-window and full attention for the 12B and 31B dense models and the 26B A4B MoE |
| Qwen3.8-Flash-Next | Larger sparse attention, 512 experts and top-10 routing |
| Inkling 2 Mini | Repeated core layers with independent state per visit |
| Hy4-flash | Sliding windows, indexed sparse latent attention and top-16 routing |
| ERNIE-5.5-Flash | Hybrid compressed attention and indexed sparse attention |
| GLM-5.3-Flash | Kimi Delta Attention, sparse latent attention and dense leading layers |

Before adding a checkpoint to the supported list, validate its tokenizer, tensor layout, packed projections and multi-token output against a reference. Check state reuse and concurrent requests separately before enabling the console. Keep hardware decisions in the memory planner and device capability checks.
