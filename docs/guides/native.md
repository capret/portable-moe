# Native Qwen generation and speculative decoding

[Documentation](../README.md) · [Model coverage](models.md) · [Web console](console.md) · [Serving settings](serving.md)

Choose a checkpoint below and run its commands from the repository root. The download examples use the Hugging Face CLI (`hf`). If the files already exist, skip the download. Run `cargo run --release --locked -- native --help` to list generation options.

[Qwen4](#native-qwen4-generation) · [Qwen3.8-27B](#qwen38-27b) · [Qwen3.5 and Qwen3.6](#qwen35-and-qwen36) · [Vulkan acceleration](#accelerated-vulkan-inference) · [DFlash 2](#optional-dflash-2-decoding)

## Native Qwen4 generation

The default checkpoint consists of three Q2_K shards of [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11). Keep them together in `artifacts/qwen4-q2k/` and leave them unchanged while the engine has them mapped. Unload other full models before running the CLI or GPU tests.

Start with a short arithmetic prompt. The second generation command uses a fixed expert cache and prompt lookup with up to three proposals. It writes a report to a new file.

```powershell
hf download ggml-org/Qwen4-35B-A3B-GGUF --revision a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11 --include "Qwen4-35B-A3B-Q2_K-*.gguf" --local-dir artifacts/qwen4-q2k
cargo run --release --locked -- native --prompt "What is 17 + 25? Answer with just the number." --tokens 8
cargo run --release --locked -- native --prompt "List the first eight prime numbers in ascending order, separated by commas." --tokens 40 --slots 64 --draft 3 --output artifacts/primes.json
```

The CLI prints JSON. For the arithmetic prompt, look for `"output": "42"` under `report`. Pass `--dir` to select a checkpoint file or directory. Keep one model per directory.

The target uses greedy text decoding with thinking disabled. Its [default context](context.md) is **8,192 tokens**, including the chat template, history and reserved answer. Qwen4 uses [sparse attention](../../src/qwen/kernels/qsa.wgsl) for long inputs. For multiple conversations, the [native console](continuous.md) can run up to eight requests with `--max-running auto`.

### Save and inspect a run

Use `--output` with a fresh filename in an existing directory. The saved JSON adds per-layer routing statistics for MoE models. The CLI refuses to overwrite an existing file.

| Field | What it tells you |
| --- | --- |
| `report.output`, `report.tokens` | Generated text and token IDs |
| `load_ms` | Model loading time, measured separately from generation |
| `first_token_ms`, `last_token_ms` | Time to the first and last visible output after loading. A speculative block can deliver several tokens at once. See the [timing protocol](../benchmarks/cold.md). |
| `report.misses`, `report.uploaded_bytes` | Expert cache misses and upload volume for the MoE request |

For long prompts and multi-turn input, replace `--prompt` with `--messages-file messages.json`. Supply a nonempty JSON array such as `[{"role":"user","content":"What is 17 + 25?"}]`. The CLI accepts user, assistant and system roles. It records the formatted prompt IDs in `prompt_ids` for exact replay.

## Qwen3.8-27B

Use [bartowski’s Q3_K_S file](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF/blob/87410e7b9a5c21e6ca70c0c9cc5237de909fe621/Qwen3.8-27B-Q3_K_S.gguf) (12.74 GB). Its SHA-256 is `ce7c28f98d4ae29dfa2cdb4377d436f2e9bcd9c96aa4e7efc9db203994b1dc46`.

```sh
hf download bartowski/Qwen3.8-27B-GGUF Qwen3.8-27B-Q3_K_S.gguf --revision 87410e7b9a5c21e6ca70c0c9cc5237de909fe621 --local-dir artifacts/qwen38-27b
cargo run --release --locked -- native --dir artifacts/qwen38-27b --prompt "List the first twelve prime numbers separated by commas." --tokens 48
```

The [dense executor](../../src/qwen/dense.rs) runs a single greedy text request through 48 gated DeltaNet layers and 16 causal attention layers. It shares the Qwen tokenizer, RoPE, attention reduction, packed block readers and GPU token selection with the MoE engine. The prediction layer is skipped. Both prefill and decode process one token at a time. The CLI accepts `--prompt` or `--messages-file`, `--tokens`, `--context` and `--output`. Console sessions, batching, expert controls and speculative decoding are unavailable for this profile.

The embedding table stays mapped in host memory. GPU storage includes about 10.97 GiB of packed weights, 150 MiB of recurrent state and 128 KiB of FP32 KV per position, plus scratch and temporary uploads. The CLI uses the formatted prompt length plus the requested output limit for KV allocation. The configured context is an upper bound. The memory plan checks model length, binding limits and available adapter memory when reported. The JSON `memory` fields describe payload sizes. Drivers and other applications can consume additional memory.

On the RX 9070 XT the native path returned 42 for the arithmetic prompt, Paris for a one-word capital question, the first twelve primes in order and the requested word from the beginning of a 150-token prompt. These are short functional checks. Long-context accuracy remains unverified.

## Qwen3.5 and Qwen3.6

The [Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) and [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) 35B-A3B text backbones share the `qwen35moe` architecture. Choose one of these 13.5 GB files. Other sizes and quantizations can have incompatible tensor types even when the filenames look similar.

| Checkpoint | SHA-256 |
| --- | --- |
| [Qwen3.6 Q2_K](https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF/blob/5c2410d71524f4f72b023ce8daf7a80528226d5f/Qwen_Qwen3.6-35B-A3B-Q2_K.gguf) | `673142cca6255bbb19774c8d438220d9ecfc3c8b215bc619d5e801bc37a35405` |
| [Qwen3.5 Q2_K](https://huggingface.co/bartowski/Qwen_Qwen3.5-35B-A3B-GGUF/blob/3d2a22d4eb631b9c8fd2be94599dc2fd84b4a595/Qwen_Qwen3.5-35B-A3B-Q2_K.gguf) | `49533d47d170c0dad00e38f3aab0d8a5556654caa8144a7e6f3480c8e6761201` |

```sh
hf download bartowski/Qwen_Qwen3.6-35B-A3B-GGUF Qwen_Qwen3.6-35B-A3B-Q2_K.gguf --revision 5c2410d71524f4f72b023ce8daf7a80528226d5f --local-dir artifacts/qwen36-q2k
cargo run --release --locked -- native --dir artifacts/qwen36-q2k --prompt "What is 17 + 25? Answer with just the number." --tokens 8
```

```sh
hf download bartowski/Qwen_Qwen3.5-35B-A3B-GGUF Qwen_Qwen3.5-35B-A3B-Q2_K.gguf --revision 3d2a22d4eb631b9c8fd2be94599dc2fd84b4a595 --local-dir artifacts/qwen35-q2k
cargo run --release --locked -- native --dir artifacts/qwen35-q2k --prompt "What is 17 + 25? Answer with just the number." --tokens 8
```

The loader reads GGUF metadata and validates the 40-layer text backbone. It skips the extra multi-token prediction layer. Chat uses the non-thinking template. DFlash 2 weights in this project are specific to Qwen4. Image input and tool calls are unsupported.

The GPU reads routed experts in their original Q2_K and Q3_K formats. [Per-layer expert sizes](caching.md#moving-expert-weights) come from the GGUF tensor strides. At 64 uniform slots per layer, both pinned models use 2,650 MiB of expert storage. The loader converts dense K-quant matrices to Q8_0 in memory and converts embedding rows on demand. This introduces rounding and can change token choices. It never rewrites the checkpoint.

The ten full-attention layers attend to the complete causal history. Frequency-guided KV migration uses sparse index samples and is specific to Qwen4. For requests that can reach 2,052 tokens, [tiled attention](../../src/qwen/kernels/full_attention.wgsl) accumulates the softmax over 64 rows at a time. Long prompts cost more compute than short ones. The model metadata declares 262,144 positions. Available memory, binding limits and the selected KV precision determine the [active context](context.md).

### Radeon validation

Both pinned checkpoints passed the [native text tests](../../src/qwen/qwen35_tests.rs) on an RX 9070 XT with Windows and Vulkan. The [console](console.md#choose-a-checkpoint) returned 42 for the arithmetic prompt and 119 grams for bin 17 in a 603-token inventory. Each model also answered two concurrent requests and recovered a label from the start of a 2,139-token prompt. These checks cover routing, generation and the switch to full attention. They do not establish accuracy at the advertised context limit.

Run the [model-specific tests](development.md) with the console unloaded. To repeat the arithmetic and inventory checks in the console, load the selected model on port 8744 and run the following command.

```sh
python tools/smoke_qwen.py --native --port 8744
```

## Accelerated Vulkan inference

After [checking matrix support and numerical parity](kernels.md#verify-cooperative-matrix-support), try the configuration below. It enables matrix kernels for prompt projections and routed experts, specialized decode kernels and adaptive placement. The engine uses one Vulkan adapter and reads the original GGUF files.

```sh
cargo run --release --locked -- native --slots adaptive --cache-layout tiered --cache-policy adaptive --gpu-route-layers 40 --expert-host-mib 4096 --short-windows --kv-cache f16 --prefill-kernel matrix --expert-kernel matrix --overlap-transfers --prompt "What is 17 + 25? Answer with just the number." --tokens 8
```

For prompt chunks of 64 or more tokens, these settings enable [tiled convolution](kernels.md#attention-and-recurrent-kernels). With FP16 KV and fixed 32-lane subgroups supporting shuffle operations, they also enable parallel DeltaNet reductions. The changed FP32 summation order can affect generated tokens. Use the [lookup checks](../benchmarks/cold.md#long-document-spot-checks) when comparing configurations.

The example limits host memory for expert weights to 4 GiB. A higher cap can let more layers use GPU routing, at the cost of additional memory and setup time. Check the [cache plan](caching.md#adaptive-vram-and-bounded-host-caching) to see how many layers fit. Leave the model loaded when testing repeated requests.

If the adapter lacks compatible matrices, omit `--overlap-transfers` and use `--expert-kernel standard`. Choose `--prefill-kernel f16` when shader FP16 is available, or `standard` otherwise.

## Optional DFlash 2 decoding

Download the optional [RadixArk DFlash 2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) once. Keep it under `artifacts/qwen4-dflash2/` even if the target uses a custom `--dir`. The weights occupy about 790 MB.

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --include "config.json" "model.safetensors" "LICENSE" "README.md" --local-dir artifacts/qwen4-dflash2
```

Check `model.safetensors` with `sha256sum` on Linux or `Get-FileHash` in PowerShell. The expected SHA-256 is `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`.

The loader maps the draft checkpoint read-only and copies its tensors into engine storage. Keep the file unchanged until loading finishes. The mapping is then released. Keep the Qwen4 GGUF shards unchanged throughout inference.

Qwen4 checks every proposal. [Auto mode](../../src/qwen/speculation.rs) measures time per committed token and switches between drafting and ordinary greedy decoding within a request. Start with Auto when the predictability of your text varies.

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

Qwen4 always verifies against the full vocabulary. A smaller shortlist reduces scoring work but can also reduce acceptance. Check vocabulary size, call counts, time per call and overall decode speed in **Requests**. The [bundled vocabulary](../../data/basalt/README.md) includes its source and license.

## Adaptive verification

Use `--verify-window adaptive` to shorten uncertain proposal blocks before running Qwen4. The target still determines every output token. The [platform results](../benchmarks/README.md) use this option for native DFlash runs.

```powershell
cargo run --release --locked -- native --draft 7 --verify-window adaptive --prompt "Explain why sunsets look orange." --tokens 96
cargo run --release --locked -- console --native --verify-window adaptive --gpu-route-layers 40 --cache-policy adaptive --cache-layout profiled --prefill-kernel f16 --prefill-routing auto --expert-kernel matrix --port 8758
```

In **Chat → Settings**, select DFlash 2 **Auto** or a limit of at least three, then toggle **Adaptive verification**. The console starts with drafting off. When starting without the flag, the default verification window is `full`. A native DFlash 2 request can override it with `"verify_window": "adaptive"` or `"full"` beside `"draft": "auto"` or a positive limit. The vocabulary and verification controls are independent. **Requests** shows target decode rows, blocks shortened and proposals skipped.

Both DFlash 2 and prompt lookup commit the accepted prefix from a journal of recurrent state updates. Rejected guesses leave the target state at the last accepted token.

## Experimental short-window decode

`--short-windows` enables [fused projections and stream mixing](kernels.md#short-window-decode), a column-wise DeltaNet verifier and [specialized expert kernels](kernels.md#packed-expert-projections). It is off by default. The engine selects the gate and down projections independently based on subgroup support.

The scheduler groups consecutive GPU-routed layers until a readback or multi-wave operation requires a boundary. When all 40 layers qualify, the engine can also [record the next command buffer](../../src/qwen/recording.rs) during GPU execution. Inspect **Requests → Command recording** for the number of steps prepared ahead of time.

Use `native --profile-host` for counters and host timings with grouping and recording ahead still enabled. Use `native --profile` for per-stage GPU timestamps where available. Timestamp collection changes the dispatch schedule. Choose one mode and disable profiling for final timings.

```powershell
cargo run --release --locked -- console --native --start-unloaded --short-windows --verify-window adaptive --port 8763
```

`--start-unloaded` opens the native console without loading the model. Select **Load model** when ready. **Hardware** shows the engine's decode setting. **Requests** shows target batch sizes, dispatches removed by fusion and compute passes saved. The example uses CPU routing, which still needs a readback per layer. See [GPU routing](caching.md#optional-gpu-routing) for the memory cost of moving routing to the GPU. To use the same scheduling in the CLI, add `--short-windows` to `native`. To exercise speculative verification with DFlash 2, also set `--draft 7 --verify-window adaptive`.
