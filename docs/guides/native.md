# Qwen4 generation and speculative decoding

[Documentation](../README.md) / [Project](../../README.md)

## Native Qwen4 generation

This engine targets the three Q2_K shards of [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11). It uses greedy target decoding with reasoning off. The native console can [batch up to eight requests continuously](continuous.md) with `--max-running auto`. The context defaults to **8,192 tokens** including its template, history and requested answer. Use [automatic or fixed context sizing](context.md) to change that budget. The native GPU implementation uses [Qwen4 sparse attention](../benchmarks/radeon/amd-qsa.md) for long inputs. Video, images, tool use and sampling are outside this prototype.

From the project root, use the existing files under `artifacts/qwen4-q2k/` or download them once. Keep the shards immutable while the engine has them mapped. Unload other full models before running the CLI or GPU tests.

```powershell
hf download ggml-org/Qwen4-35B-A3B-GGUF --revision a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11 --include "Qwen4-35B-A3B-Q2_K-*.gguf" --local-dir artifacts/qwen4-q2k
cargo run --release --locked -- native --prompt "What is 17 + 25? Answer with just the number." --tokens 8
cargo run --release --locked -- native --prompt "List the first eight prime numbers in ascending order, separated by commas." --tokens 40 --slots 64 --draft 3 --output artifacts/primes.json
```

The CLI prints a summary. `--output` saves the prompt, generated text, token IDs, timings and full per-layer routing report to a new file. Use `--dir` for a different directory containing the same three shards.

For long prompts and multi-turn input, use `--messages-file messages.json` in place of `--prompt`. Supply a JSON array such as `[{"role":"user","content":"What is 17 + 25?"}]`. The CLI accepts user, assistant and system roles. It records the formatted prompt IDs in `prompt_ids` for exact replay. The timestamps `first_token_ms` and `last_token_ms` measure the first and last visible generation callbacks after load. A speculative block can deliver several tokens at once. [First-request benchmark](../benchmarks/cold.md)

## Optional DFlash 2 decoding

The native engine can use a separate [RadixArk DFlash 2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) in `artifacts/qwen4-dflash2/`. See [download and validation](../benchmarks/radeon/amd-dflash.md) before enabling it. The Q2_K target checks every proposed token. [Auto mode](../benchmarks/radeon/amd-auto-draft.md) measures how long each committed token takes and switches between neural drafting and ordinary greedy decoding within a request.

```powershell
cargo run --release --locked -- native --draft auto --prompt "List the first eight prime numbers in ascending order, separated by commas." --tokens 40
cargo run --release --locked -- console --native --dflash --gpu-route-layers 40 --cache-policy adaptive --prefill-kernel f16 --port 8751
```

Use one full engine at a time. The CLI loads DFlash 2 with `--draft auto`, `--dflash`, `--draft-vocab` or `--verify-window`. When the drafter is loaded, omitting the length selects a seven-token limit. With no neural drafter, positive numeric lengths use prompt lookup. Use `--draft 0` without `--draft-vocab` or `--verify-window` for greedy decoding.

In the native console, use **Chat → Settings → DFlash 2** to choose **Off · Greedy** (default), **Auto**, or a fixed limit of one to seven tokens. The adaptive expert cache is a separate control. **Requests** shows accepted proposals, drafting time and how many state commits were partial. For Auto it also shows greedy steps, draft batches, fallback and retry counts, and recent costs per token. API clients can pass `"draft": "auto"` to `POST /api/runs` on a native console advertising `native.supports_auto_draft`.

**Draft vocabulary** becomes available when DFlash 2 is active. The CLI and native console accept `--draft-vocab full|reduced|guarded`. The console also accepts a per-request `"draft_vocab": "guarded"` with `"draft": "auto"` or a positive length. Switching vocabularies preserves an eligible chat prefix.

| Setting | Rows scored by DFlash 2 |
| --- | --- |
| Full (default) | All 248,320 tokens |
| Reduced | Basalt's 24,000-token list plus unique tokens from the conversation |
| Guarded | Full on the first call and when at least 4 of the last 32 tokens fall outside the base list. Reduced otherwise. |

Qwen4 always verifies against all tokens. On the RX 9070 XT, Reduced cut average drafting time per call by 36% in Auto, yet lowered pooled decode speed by 3.3% across seven prompts. A separate nine-prompt experiment found a 1.1% gain with Guarded in Auto. Both comparisons used a paired Full control. **Requests** shows vocabulary size, call counts and time per call. See [Radeon measurements and reproduction](../benchmarks/radeon/amd-draft-vocab.md) for the trade-offs.

## Adaptive verification

**Recommended for this Radeon with DFlash 2.** Use `--verify-window adaptive` to shorten uncertain proposal blocks before running Qwen4. The target still determines every output token. In a nine-prompt comparison with full draft vocabulary, adaptive verification raised pooled decode throughput from 80.17 to 101.56 tokens/s with a seven-token limit and from 91.03 to 99.92 with Auto. [Per-prompt results, GPU measurements and reproduction](../benchmarks/radeon/amd-verify-window.md)

```powershell
cargo run --release --locked -- native --draft 7 --verify-window adaptive --prompt "Explain why sunsets look orange." --tokens 96
cargo run --release --locked -- console --native --verify-window adaptive --gpu-route-layers 40 --cache-policy adaptive --cache-layout profiled --prefill-kernel f16 --prefill-routing auto --expert-kernel matrix --port 8758
```

In **Chat → Settings**, select DFlash 2 **Auto** or a limit of at least three, then toggle **Adaptive verification**. The console starts with drafting off. When starting without the flag, the default verification window is `full`. A native DFlash 2 request can override it with `"verify_window": "adaptive"` or `"full"` beside `"draft": "auto"` or a positive limit. The vocabulary and verification controls are independent. **Requests** shows target decode rows, blocks shortened and proposals skipped.

Both DFlash 2 and prompt lookup now commit only the verified prefix of each block. This works automatically with either verification window. With adaptive verification on the RX 9070 XT, replacing full recurrent checkpoints raised pooled throughput from **101.60 to 106.64 tokens/s** at a seven-token limit and **99.29 to 102.20** with Auto. DFlash recovery buffers use **65.625 MiB less**. [Per-prompt measurements and state parity checks](../benchmarks/radeon/amd-recovery.md)

## Experimental short-window decode

`--short-windows` enables specialized projections for one to eight rows, a column-wise DeltaNet verifier and faster routed expert kernels during decode. The default stays off. The down projection uses subgroup shuffles where the adapter supports 32- or 64-lane subgroups. The gate/up improvement also works with the standard down projection.

On the RX 9070 XT, reading Q8_0 weights in pairs of quantization blocks raised pooled DFlash 2 decode **2.01%**, from 189.98 to 193.81 tokens/s. These WGSL kernels keep FP32 arithmetic. The experimental FP16 cooperative matrix kernels took longer at verification widths and remain in the GPU tests. [Matrix comparison, production results and reproduction](../benchmarks/radeon/amd-packed-verification.md)

The [previous projection benchmarks](../benchmarks/radeon/amd-block-projections.md) measured the introduction of weight sharing across eight tokens and activation reuse across adjacent channels. Those changes increased pooled DFlash 2 decode **5.22%** from 180.62 to 190.05 tokens/s. Both optimizations keep the existing single-token kernels.

The same flag enables a one-token DeltaNet kernel and vectorized expert ranking for direct GPU routing. With the previous scheduling optimizations already enabled, these raised pooled greedy decode **5.82%** and DFlash 2 decode **1.31%** on the RX 9070 XT. The release keeps the existing cache copy grid. [Kernel measurements and reproduction](../benchmarks/radeon/amd-direct-decode.md)

The engine also prepares shorter dispatch lists when it loads the weights. During decode, it records consecutive GPU-routed layers in a single compute pass until it needs a host readback or a multi-wave planner. Detailed GPU timestamps require separate passes and turn off grouping. With all 40 GPU routing layers and 143 expert slots per layer on average, median DFlash 2 decode increased **5.16% to 7.00%** across three prompts on the RX 9070 XT. [Scheduling results and settings](../benchmarks/radeon/amd-decode-schedule.md) · [Expert decode measurements](../benchmarks/radeon/amd-expert-decode.md) · [Earlier projection and DeltaNet trials](../benchmarks/radeon/amd-short-windows.md)

When all 40 layers use direct GPU routing, `--short-windows` also records the next command buffer while the GPU runs. Each decode width gets one pending buffer for the duration of the request. **Requests → Command recording** shows how many target steps were ready in advance. This raised pooled greedy throughput from **85.51 to 91.65 tokens/s** and DFlash 2 from **172.45 to 178.05 tokens/s** over the grouped schedule on the RX 9070 XT. [Command recording trials and full GPU launch settings](../benchmarks/radeon/amd-recording.md)

```powershell
cargo run --release --locked -- console --native --start-unloaded --short-windows --verify-window adaptive --port 8763
```

`--start-unloaded` opens the native console without loading the model. Select **Load model** when ready. **Hardware** shows the engine's decode setting. **Requests** shows target batch sizes, dispatches removed by fusion and compute passes saved. The example uses CPU routing, which still needs a readback per layer. See [GPU routing](caching.md#optional-gpu-routing) for the memory cost of moving routing to the GPU. To use the same scheduling in the CLI, add `--short-windows` to `native`. To exercise speculative verification with DFlash 2, also set `--draft 7 --verify-window adaptive`.
