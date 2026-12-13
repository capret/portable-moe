# Benchmarks

[Documentation](../README.md) · [Trial data](data/README.md) · [Comparison methodology](../guides/measurements.md)

## Comparing fresh processes

[First-request benchmark](cold.md) covers structured output, conversation, prose and four retrieval lengths. It runs each engine in isolation and records first-token latency and generation speed.

## GeForce RTX 5090 on Linux

[Qwen4 on a single RTX 5090](rtx-5090.md) compares portable-moe greedy and DFlash 2 with llama.cpp using the same GGUF weights. A separate Basalt run uses its NVFP4 pack. The report includes all seven task checks, standard expert controls and repeats of the failed long-context lookups.

## Radeon RX 9070 XT on Windows

Start with [tiered placement](radeon/amd-tiered.md), [adaptive VRAM](radeon/amd-adaptive.md) and [engine comparisons](radeon/amd-resident.md). The reports below cover different engine revisions and workloads. Read each report's test conditions before comparing speeds.

### Memory and serving

- [Adaptive VRAM and tiered Qwen4 expert caching](radeon/amd-adaptive.md)
- [Automatic expert cache sizing on the Radeon RX 9070 XT](radeon/amd-cache-budget.md)
- [Layer-specific expert cache sizes on AMD](radeon/amd-cache-layout.md)
- [INT8 target KV for native Qwen4](radeon/amd-int8-kv.md)
- [FP16 KV storage on Radeon](radeon/amd-kv.md)
- [Tuning Qwen4 expert residency at 143 slots per layer](radeon/amd-large-cache.md)
- [Adaptive expert residency on the Radeon RX 9070 XT](radeon/amd-residency.md)
- [Qwen4 on the RX 9070 XT · transfer overlap and resident experts](radeon/amd-resident.md)
- [Two resident Qwen4 chat sessions](radeon/amd-sessions.md)

### Routing and prefill

- [Qwen4 expert read-ahead and interleaved transfers on AMD](radeon/amd-expert-pipeline.md)
- [Grouped Qwen4 prefill on the Radeon RX 9070 XT](radeon/amd-grouped-prefill.md)
- [GPU routing for grouped Qwen4 experts](radeon/amd-matrix-routing.md)
- [Dense prompt projections on the Radeon RX 9070 XT](radeon/amd-prefill.md)
- [Faster DeltaNet prefill on the RX 9070 XT](radeon/amd-prompt-delta.md)
- [GPU prompt routing on the RX 9070 XT](radeon/amd-prompt-routing.md)
- [Native Qwen4 sparse attention at 8K](radeon/amd-qsa.md)

### Speculative decoding

- [Automatic DFlash 2 scheduling on AMD](radeon/amd-auto-draft.md)
- [Batching DFlash 2 for concurrent Qwen4 chats](radeon/amd-batched-dflash.md)
- [Qwen4 DFlash 2 on the Radeon RX 9070 XT](radeon/amd-dflash.md)
- [Qwen4 draft scoring on the RX 9070 XT](radeon/amd-draft-head.md)
- [Qwen4 DFlash 2 draft vocabulary on the Radeon RX 9070 XT](radeon/amd-draft-vocab.md)
- [Qwen4 speculative verification on the Radeon RX 9070 XT](radeon/amd-packed-verification.md)
- [Recurrent state during Qwen4 verification](radeon/amd-recovery.md)
- [GPU expert routing for Qwen4 verification on AMD](radeon/amd-verify-routing.md)
- [Adaptive DFlash 2 verification on the RX 9070 XT](radeon/amd-verify-window.md)

### Kernels, profiling and comparisons

- [Multi-token projections for Qwen4 on AMD](radeon/amd-block-projections.md)
- [Qwen4 decode scheduling on the RX 9070 XT](radeon/amd-decode-schedule.md)
- [Direct expert routing and one-token DeltaNet on AMD](radeon/amd-direct-decode.md)
- [Routed expert decode on the RX 9070 XT](radeon/amd-expert-decode.md)
- [Quantized expert matrices on the Radeon RX 9070 XT](radeon/amd-expert-matrix.md)
- [CPU and GPU expert execution on the RX 9070 XT](radeon/amd-hybrid.md)
- [Faster Qwen4 attention and recurrent layers](radeon/amd-kernels.md)
- [Where the Qwen4 prefill gains came from](radeon/amd-profile.md)
- [Qwen4 command recording on the RX 9070 XT](radeon/amd-recording.md)
- [Qwen4 short-window decode on AMD](radeon/amd-short-windows.md)
- [Qwen4 comparison on the Radeon RX 9070 XT](radeon/amd-strata.md)
