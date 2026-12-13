# GPU kernels and profiling

[Documentation](../README.md) / [Project](../../README.md)

## Verify cooperative matrix support

A compatible 16×16×16 shape only confirms that the driver advertises support. Check the numerical output on a new GPU or driver. The projection test uses synthetic inputs. The expert and routing tests read the Qwen4 checkpoint.

```sh
cargo test --release --locked --lib cooperative_projections -- --ignored --nocapture
cargo test --release --locked --lib matrix_expert_parity -- --ignored --nocapture
cargo test --release --locked --lib mixed_matrix_routing -- --ignored --nocapture
```

Run each command in a fresh process. A prior GPU initialization can exclude experimental features. If any check fails, use `--expert-kernel standard` and `--prefill-kernel f16`, or select `standard` for both on hardware without FP16. Omit `--overlap-transfers` with standard experts.

The matrix shaders share the subgroup count through element 256 of the output tile. The initial 16×16 accumulator reads only elements 0 through 255. Using a separate scalar in workgroup memory caused incorrect matrix values in testing on the RTX 5090. The current layout keeps the workgroup arrays in whole tiles.

## Prompt projection kernels

`portable-moe info` reports the adapter's FP16 support, the cooperative matrix shapes exposed through wgpu and compatibility with the experimental kernel. Use `--prefill-kernel` with `native` or `console --native`. The default is `standard`.

| Mode | Prompt projection arithmetic | Requirements |
| --- | --- | --- |
| `standard` | Existing FP32 projections for one or four rows | Normal Vulkan setup |
| `tiled` | 32×32 FP32 tiles and FP32 accumulation | Normal Vulkan setup |
| `f16` | FP16 workgroup storage with FP32 dot products and accumulation | Shader FP16 |
| `matrix` | Hardware cooperative matrix operations with FP16 inputs and FP32 accumulation | Experimental wgpu feature, compatible 16×16×16 shape, 32- or 64-lane subgroups |

The three optional modes apply to aligned Q8_0 and BF16 projections in layer batches of at least 64 new prompt tokens. Short batches, verification and decode retain the standard path. Router weights, routed experts, the output head, recurrent state and KV cache keep their existing formats. Changing projection order or precision can change the answer. The console and native report expose the selected kernel and the number of prompt tokens that actually used the larger tiles. [Radeon tests, requirements and measurements](../benchmarks/radeon/amd-prefill.md)

## Cooperative matrices for routed experts

[Earlier prompt transfer trials](../benchmarks/radeon/amd-expert-pipeline.md) measured faster prefill with interleaved transfers on the RX 9070 XT. [Repeated prompt checks](elastic-serving.md) later found occasional routing differences. The revised grid overlaps down transfers with scalar gate/up operations and keeps cooperative matrix dispatches read-only on expert weights. Use `--overlap-transfers` with `--expert-kernel matrix` and GPU routing to enable it. Separate transfers remain the default.

Use `--expert-kernel matrix` with `native` or `console --native` to accelerate groups of prompt tokens that select the same expert. The Q2_K gate and up projections and Q4_K down projection retain their packed weights. They use FP16 matrix inputs with FP32 accumulation. This is independent of `--prefill-kernel` for dense projections. The default expert kernel remains `standard`.

The matrix kernel groups pairs of 16-row tiles assigned to the same expert. It reads a 256-value quantization block ahead of the matrix operations. With separate transfers it loads the Q2_K gate/up and Q4_K down weights before evaluating expert tiles. Overlap moves the down weights alongside scalar gate/up jobs in eligible waves. Matrix-only waves use separate fills. Short GPU-routed chunks, single-token decode and DFlash verification retain FP32 expert math. `--short-windows` controls the direct decode kernels independently. [Read-ahead and transfer measurements](../benchmarks/radeon/amd-expert-pipeline.md) · [Earlier grouping trials](../benchmarks/radeon/amd-grouped-prefill.md) · [Original matrix precision checks](../benchmarks/radeon/amd-expert-matrix.md)

```powershell
cargo run --release --offline --locked -- console --native --dflash --gpu-route-layers 40 --cache-policy adaptive --cache-layout profiled --prefill-kernel f16 --prefill-routing auto --expert-kernel matrix --port 8755
```

On a console launched this way, **Chat → Settings → Prompt experts** switches between Matrix FP16 and Standard FP32 for the next message. Switching clears prefix reuse. **Requests** reports expert assignments, 16-row tiles and tile pairs. Each pair counts as two tiles in the total. The `interleaved_fills` counter measures how many down transfers shared a dispatch with gate/up.

## Attention and recurrent kernels

The native engine splits attention across groups of 64 positions. For prompt chunks of 9 or more tokens, each GPU thread keeps one 128-value DeltaNet state column while the workgroup loads query and key vectors four tokens at a time. Shorter chunks, decode and draft verification keep the original shared-state path. Each attention layer selects up to 512 complete four-token pools and includes the partial tail.

## Execution and memory

- Rust parses the GGUFs, tokenizes the conversation, looks up token and n-gram embeddings on demand, and by default selects the top eight experts per layer. Two WGSL reductions select the highest scoring token on the GPU, with the lowest ID winning ties. Each output ID takes four bytes. GPU routing adds 32 bytes of feedback per enabled layer per predicted row. The built-in chat formatter covers text turns with reasoning disabled.
- The WGSL graph runs the 40 layers on the Vulkan device shared with Burn and CubeCL. It includes four hyperconnection streams, 30 recurrent DeltaNet layers, ten attention layers with a KV cache, shared experts, routed experts and the output head. The graph follows the [Qwen4 architecture implementation](https://github.com/ggml-org/llama.cpp/blob/b13171/src/models/qwen4exp.cpp) and has no llama.cpp runtime dependency.
- Dense weights stay on the GPU. Each layer also owns a bounded cache of packed experts with LRU or adaptive eviction. The default 64 slots per layer reserve 3.05 GiB across the model for routed weights alone. Each GPU cache fill copies 1,277,952 bytes from the mapped files or a packed host-visible buffer. The scheduler groups all uses of an expert and processes residents first. It splits a layer into groups that fit the cache, submits each group before reusing its slots, and retains the original top-eight summation order. Repeated selections within a batch count as hits. A reusable wgpu staging belt packs the three projections into one transfer per fill. Reported weight bytes exclude CPU results, dense weights, staging overhead and OS file reads.
- Gate and up projections share a kernel that decodes Q2_K blocks and applies SwiGLU. The down projection decodes Q4_K and weights each result by its router probability. The default path synchronizes with the host at each layer for routing.
- By default the native console retains **two independent chats** on the GPU. Each can reuse an exact token prefix across alternating turns. Both share the model and physical expert cache. By default one request runs at a time and each chat has its own context budget. With continuous batching, active requests draw 64-token pages from a single shared budget. Benchmark requests disable prompt reuse. [Session API, memory cost and Radeon tests](../benchmarks/radeon/amd-sessions.md)
- Prompt lookup and DFlash 2 share a verifier for up to seven proposals. Each verified block records compact recurrent updates. The engine commits the anchor and accepted prefix without copying the full state or replaying experts. Verification still counts toward expert traffic. See [Radeon measurements and recovery tests](../benchmarks/radeon/amd-recovery.md). [Basalt's Qwen4 implementation](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md) uses different weight packs and also supports MTP.

## Profiling

Use `native --profile` to include per-stage timings and byte counts in the JSON report. In the updated native console, enable **Chat → Settings → Profile stages** before sending a message. Open **Requests → Profile** on that request. The equivalent JSON option for `POST /api/runs` is `"profile": true`. Profiling defaults to off.

GPU durations use timestamp queries where supported. The host's wait and readback time includes pending GPU work. Adding the GPU and host totals would double-count time. Transfer preparation measures the host's work to fill staging memory. Transfer byte counts exclude timestamp diagnostics. An adapter without timestamp support still reports host timings and counters.

The standard prefill path reuses each decoded vector of weights across four tokens. Up to 768 prompt tokens share a routing readback per CPU-scheduled layer on the tested adapter. The engine automatically lowers the batch ceiling for smaller storage bindings. The scratch buffer occupies about 392 MiB with 768 rows. `--prefill-batch N` limits tokens scheduled per batch within that allocation. Each request can verify up to eight rows. Multi-slot engines reserve up to 32 rows across requests, increasing scratch by about 22.73 MiB at the same prefill capacity. Smaller storage bindings can reduce this ceiling to 24, 16 or eight.
