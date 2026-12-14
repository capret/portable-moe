# Native model coverage

[Documentation](../README.md) · [Verified GGUF files](native.md) · [Qwen4 optimization comparison](basalt-comparison.md)

The table follows the [models in Basalt’s README](https://github.com/jesdga95/basalt#models) and its [model guides](https://github.com/jesdga95/basalt/blob/main/docs/models/index.md). A supported entry here means that portable-moe generated text from the listed GGUF on Vulkan. Basalt packs, vision, sampling and auxiliary drafters have separate requirements. A matching family name alone cannot establish checkpoint compatibility.

| Basalt entry | Native text generation | Architecture or remaining work |
| --- | --- | --- |
| Qwen3.8-Flash-Next | Planned | Larger Qwen4-style sparse attention, 512 experts and top-10 routing |
| DeepSeek-V4.1-Flash | In development | [40 text blocks](deepseek.md), both Engram tables, shared compressed KV, independent index refreshes and adaptive expert caching. On a sliced checkpoint, [wgpu prefill and four feedback steps](deepseek.md#incremental-results) matched all five CPU predictions and 200 recorded block outputs |
| Qwen3.8-27B | [CLI](native.md#qwen38-27b) | 64 dense blocks, gated DeltaNet and causal attention |
| Qwen4-35B-A3B | [CLI and console](native.md#native-qwen4-generation) | Sparse attention, per-layer embeddings, hyper-connections and optional DFlash 2 |
| Qwen3.6-35B-A3B | [CLI and console](native.md#qwen35-and-qwen36) | Gated DeltaNet, full attention and mixed K-quant experts |
| Hy4-flash | Planned | Sliding windows, indexed sparse latent attention and top-16 routing |
| Inkling 2 Mini | Planned | Repeated core layers with independent state per visit |
| ERNIE-5.5-Flash | Planned | Hybrid compressed attention and indexed sparse attention |
| Gemma 4 | Planned | 12B and 31B dense models and 26B A4B MoE, sliding-window and full attention |
| GLM-5.3-Flash | Planned | Kimi Delta Attention, sparse latent attention and dense leading layers |

[Qwen3.5-35B-A3B](native.md#qwen35-and-qwen36) is an additional supported MoE checkpoint. It shares the Qwen3.6 runtime.

## Staging the remaining work

1. **DeepSeek-V4.1-Flash.** Validate complete shards and additional prompts against upstream inference. Exercise longer sequences, including local window wraparound and sparse selection beyond 512 compressed rows.
2. **Dense and sliding-window attention.** Start with Gemma 4 12B. Validate its tokenizer, normalization, attention pattern and output logits before extending to 31B and 26B A4B.
3. **Variable MoE geometry.** Generalize layer counts, expert counts, router selection and physical state ownership for Qwen3.8-Flash-Next and Inkling 2 Mini.
4. **Compressed and latent attention.** Introduce the distinct attention and indexing kernels needed by Hy4, ERNIE and GLM. Validate each family separately.

Each stage needs checkpoint validation, packed projection checks, multi-token generation and a reference comparison before serving. A small synthetic tensor test alone does not qualify a model for the console. Keep hardware decisions in the memory planner and device capability checks. Model shape and quantization belong to the checkpoint.
