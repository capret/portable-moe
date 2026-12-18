# GPU kernels and profiling

[Documentation](../README.md) · [Accelerated inference](native.md#accelerated-vulkan-inference) · [GPU routing](gpu-routing.md) · [Developer guide](development.md)

This guide follows Qwen4 on a single wgpu Vulkan device. The [WGSL compute shaders](../../src/qwen/kernels/) use the device’s features, subgroup limits and workload shape to select eligible operations. For a first run, use the default kernels. Then test the three options independently.

| Option | Work it controls |
| --- | --- |
| `--prefill-kernel` | Dense projections while processing the prompt |
| `--expert-kernel` | Routed expert projections while processing the prompt |
| `--short-windows` | Specialized kernels for decode and draft verification |

[Execution](#execution-and-memory) · [Compatibility checks](#verify-cooperative-matrix-support) · [Prompt projections](#prompt-projection-kernels) · [Decode](#short-window-decode) · [Routed experts](#cooperative-matrices-for-routed-experts) · [Profiling](#profiling)

## Execution and memory

1. **Prepare inputs.** Rust maps the GGUF shards, tokenizes the conversation and gathers Q8_0 and IQ4_NL embedding blocks. The [embedding shader](../../src/qwen/kernels/embedding.wgsl) expands 3,344 bytes per target row into four streams and the n-gram features.
2. **Process layers.** The [layer graph](../../src/qwen/layer.rs) runs 30 recurrent DeltaNet layers and ten attention layers. Dense weights stay on the GPU. Each layer also runs one shared expert and eight routed experts per token.
3. **Route and stage experts.** By default, Rust reads the router scores and selects experts. [GPU routing](gpu-routing.md) can eliminate the per-layer wait. The scheduler groups uses of an expert, processes resident assignments first and fills missing slots in waves. The [cache](caching.md) sizes itself from the adapter budget by default. With 64 uniform slots per layer Qwen4 uses about 3.05 GiB across 40 layers. Each Qwen4 fill transfers 1,277,952 bytes of weights. Repeated selections within a batch count as hits.
4. **Choose the next token.** Two GPU reductions find the highest score and break ties by lowest token ID. A token ID consumes four bytes. GPU routing adds 32 bytes of feedback per enabled layer per predicted row.
5. **Commit state.** Prompt lookup and [DFlash 2](native.md#optional-dflash-2-decoding) share a verifier for up to seven proposals. It commits the accepted prefix using a journal of recurrent updates. Rejected guesses still incur expert traffic. [Continuous batching](continuous.md#pool-and-scheduling-rules) shares the weights, physical expert cache and attention pool across chats.

## Verify cooperative matrix support

A compatible 16×16×16 shape only confirms that the driver advertises support. Check the numerical output on a new GPU or driver. The projection test uses synthetic inputs. The expert, routing and transfer tests read the Qwen4 checkpoint. The [transfer tests](caching.md#moving-expert-weights) check the exact bytes in reused slots, untouched gaps and packed embedding rows.

```sh
cargo test --release --locked --lib cooperative_projections -- --ignored --nocapture
cargo test --release --locked --lib matrix_expert_parity -- --ignored --nocapture
cargo test --release --locked --lib mixed_matrix_routing -- --ignored --nocapture
cargo test --release --locked --lib -- --ignored --nocapture --test-threads=1 staged_wave_matches_gguf packed_prompt_matches_cpu
```

Run each command in a fresh process. A prior GPU initialization can exclude experimental features. If any check fails, use `--expert-kernel standard` and `--prefill-kernel f16`, or select `standard` for both on hardware without FP16. Omit `--overlap-transfers` with standard experts.

The matrix shaders use element 256 of the output tile for the subgroup count. The initial 16×16 accumulator reads elements 0–255. This layout preserves the alignment of the workgroup arrays.

## Prompt projection kernels

`portable-moe info` reports the adapter's FP16 support, the cooperative matrix shapes exposed through wgpu and compatibility with the experimental kernel. Use `--prefill-kernel` with `native` or `console --native`. The default is `standard`.

| Mode | Prompt projection arithmetic | Requirements |
| --- | --- | --- |
| `standard` | FP32 projections for one or four rows | Normal Vulkan setup |
| `tiled` | 32×32 FP32 tiles and FP32 accumulation | Normal Vulkan setup |
| `f16` | FP16 workgroup storage with FP32 dot products and accumulation | Shader FP16 |
| `matrix` | Hardware cooperative matrix operations with FP16 inputs and FP32 accumulation | Experimental wgpu feature, compatible 16×16×16 shape, 32- or 64-lane subgroups |

The three optional modes apply to aligned Q8_0 and BF16 projections in layer batches of at least 64 new prompt tokens. Short batches, verification and decode retain the standard path. Router weights, routed experts, the output head, recurrent state and KV cache keep their existing formats. Changing projection order or precision can change the answer. The console and native report expose the selected kernel and the number of prompt tokens that actually used the larger tiles.

Loading with `--prefill-kernel matrix` allocates one [FP16 workspace](../../src/qwen/prefill.rs) shared by the layers, at most 60 MiB at 768 rows. For a compatible projection the [panel kernel](../../src/qwen/kernels/panel.wgsl) packs weights and activations once, then reuses the tiles across output blocks. Incomplete tiles are padded and writes are masked, including the 260-output projection. Widths that do not fit use the direct kernel. The engine picks tile sizes from subgroup limits and tensor dimensions. It checks the adapter's features without matching a GPU name.

The [loader](../../src/qwen/gguf.rs) arranges dense Q8_0 weights in groups of 256. Each group has 256 code bytes followed by eight FP16 scales. This keeps every group of four codes on a word boundary without changing the size or precision of the weights. The output head and compact drafter share this layout. Token embeddings and routed experts retain their GGUF encoding. The `aligned_q8_matches_gguf` GPU test reads individual columns back against the original block bytes.

The packer writes each group of four FP16 values in one vector store. The multiplication kernel reads the same bytes as 16×16 matrix operands. On devices with variable subgroup widths, it issues four consecutive reduction steps together. The shader uses the actual subgroup count to assign the lower 16 rows. Each output still accumulates in its original order. The fixed 32-lane path keeps its width-specific kernels.

## Short-window decode

The graph stacks Q, K and V into a single Q8 projection. The shared expert's gate and up weights also share one projection. For short windows the shared expert can apply the activation in the same dispatch. The router computes the shared expert scale alongside the 256 expert scores. Its extra result has a separate destination to protect the position field.

With `--short-windows`, the engine uses the following kernels when the adapter supports subgroup operations and reports subgroup limits of 32 or 64. The separate projections remain available on other adapters.

- The [recurrent projection](../../src/qwen/kernels/recurrent_projection.wgsl) runs the 12,288 Q8_0 outputs and 64 BF16 coefficients in one dispatch. The final 32 coefficients also receive the time-step bias and softplus activation. This frees two dispatches in each of 30 recurrent layers. The weight buffer for the coefficients occupies the otherwise unused state binding during this projection.
- The [hyperconnection projection](../../src/qwen/kernels/subgroup.wgsl) computes four gates for a channel, combines the normalized streams in order and writes one mixed value. The 8,192 intermediate gates stay within their workgroups. Each layer saves two dispatches.
- The [Q8 reductions](../../src/qwen/kernels/stripe.wgsl) exchange the upper 32 partial sums through shared memory once and complete the tree with shuffles. The engine selects this or a shared-memory reduction by projection width, row count and subgroup limits. The shared gate and up projections use the same reduction before applying the activation.

To check that fused kernels preserve results, run the parity tests with the Qwen4 shards installed.

```sh
cargo test --release --locked --lib -- --ignored --nocapture --test-threads=1 recurrent_projection_parity decode_fusion_parity window_projection_parity
```

### Isolate fusion and pass grouping

The `compare_short_windows` test toggles fusion and pass grouping independently. The example uses a 37-token prompt, DFlash with seven guesses, one warm-up and three timed rounds. It also profiles a separate round. Choose a fresh output path. For a fully resident configuration, set `MOE_SLOTS=256` and `MOE_GPU_LAYERS=40` on a GPU with sufficient memory.

```sh
mkdir -p artifacts/results
MOE_SHORT_WINDOW_FILE=artifacts/results/schedule.jsonl MOE_COMPARE_SCHEDULE=1 \
  MOE_MAX_TOKENS=48 MOE_ISOLATE=1 MOE_CASE=primes MOE_ROUNDS=3 \
  MOE_GPU_LAYERS=14 MOE_SLOTS=80 MOE_DRAFT=7 \
  cargo test --release --locked --lib compare_short_windows -- --ignored --nocapture --test-threads=1
python tools/summarize_windows.py artifacts/results/schedule.jsonl --schedule --isolate --cases primes --rounds 3
```

## Packed expert projections

With `--short-windows`, the [subgroup kernels](../../src/qwen/kernels/subgroup.wgsl) read the original Q2_K and Q4_K blocks directly. There is no new model pack or expanded expert buffer. The [dispatcher](../../src/qwen/device.rs) checks Vulkan subgroup support and subgroup size limits. The general WGSL kernels remain available without subgroup support.

- **Gate and up.** Sixteen lanes share each output. Inputs 64 positions apart use different bit planes in the same Q2_K word. A lane reads the word and FP16 factors once, applies the two independent scales and accumulates both projections. The kernel applies SwiGLU before storing the hidden activation.
- **Down.** Eight lanes share each output. A lane consumes both nibbles of each Q4_K word, accumulates two blocks, then reduces the partials in the original FP32 order. The final store applies the routing probability. The shared branch and eight expert contributions still combine in rank order.
- **Scheduling.** Fixed 32-lane devices use both kernels during direct decode. Other supported subgroup configurations retain the unrolled gate kernel for direct decode and use the eight-lane down kernel. Both packed kernels also handle sparse assignments alongside prompt matrix tiles. The interleaved copy and gate dispatch retains its original grid.

The [GPU tests](../../src/qwen/expert_kernel/decode_tests.rs) compare intermediate and final values bit for bit, including sparse ranks, nonzero wave offsets and untouched rows. Launch the matrix tests in a fresh process so CubeCL initializes with the required features.

```sh
cargo test --release --locked --lib -- --ignored --nocapture --test-threads=1 time_decode_experts matrix_expert_parity interleaved_expert_parity
cargo test --release --locked --lib -- --ignored --nocapture --test-threads=1 decode_expert_sparse_waves prompt_plan_matches_cpu
cargo test --release --locked --lib paired_expert_decode -- --ignored --nocapture
```

The last test alternates the reference and selected decode kernels within one model load. It resets evictable slots, disables prefix reuse and checks output IDs, end-of-sequence status, accepted drafts and decode misses. For timings, discard round zero of each workload and take the median of rounds 1–4. The default uses 80 slots per layer and a 4,096 MiB host budget for experts. Use `MOE_SLOTS=256` to keep all experts resident if they fit.

## Cooperative matrices for routed experts

Use `--overlap-transfers` with `--expert-kernel matrix` and GPU routing to schedule eligible weight copies alongside scalar gate/up work. The [overlap shader](../../src/qwen/kernels/expert_overlap.wgsl) keeps writes separate from the cooperative matrix dispatches. The default is separate transfers.

Use `--expert-kernel matrix` with `native` or `console --native` to accelerate groups of prompt tokens that select the same expert. The Q2_K gate and up projections and Q4_K down projection retain their packed weights. They use FP16 matrix inputs with FP32 accumulation. This is independent of `--prefill-kernel` for dense projections. The default expert kernel remains `standard`.

The matrix kernel groups pairs of 16-row tiles assigned to the same expert. It reads 64 values ahead on devices with fixed 32-lane subgroups and a full 256-value quantization block on other devices. Fixed 32-lane subgroups only need one output tile per projection. On other adapters the subgroup count determines whether a second tile is needed.

With separate transfers the kernel loads the Q2_K gate/up and Q4_K down weights before evaluating expert tiles. Overlap moves the down weights alongside scalar gate/up jobs in eligible waves. Matrix-only waves use separate fills. Fully resident layers skip the fill dispatch. Short GPU-routed chunks, single-token decode and DFlash verification retain FP32 expert math.

```powershell
cargo run --release --offline --locked -- console --native --dflash --gpu-route-layers 40 --cache-policy adaptive --cache-layout profiled --prefill-kernel f16 --prefill-routing auto --expert-kernel matrix --port 8755
```

On a console launched this way, **Chat → Settings → Prompt experts** switches between Matrix FP16 and Standard FP32 for the next message. Switching clears prefix reuse. **Requests** reports expert assignments, 16-row tiles and tile pairs. Each pair counts as two tiles in the total. The `interleaved_fills` counter measures how many down transfers shared a dispatch with gate/up.

## Attention and recurrent kernels

The native engine splits attention across groups of 64 positions. For FP16 and INT8 prompt scoring, eight query heads share each key read. With FP16 KV, they also reuse the same values. The softmax kernel works through up to 256 positions at a time, retaining the original accumulation order. Each attention layer selects up to 512 complete four-token pools and includes the partial tail. The sparse selector counts scores in parallel and preserves the tie order. Rotary embeddings use precomputed inverse frequencies and reduce large angles before evaluating sine and cosine. A numerical test checks sampled positions up to one million tokens. This does not establish retrieval accuracy at that length.

For prompt chunks of at least 64 tokens, [the convolution](../../src/qwen/kernels/attention.wgsl) saves the preceding three inputs for each 16-token tile in unused expert scratch space. The tiles then run in parallel. Only the last tile updates the history carried into the next chunk. The test `tiled_conv_matches_serial` checks both output and final state, including partial tiles.

With `--prefill-kernel matrix --short-windows --kv-cache f16` on devices with fixed 32-lane subgroups and shuffle support, [the DeltaNet kernel](../../src/qwen/kernels/team_delta.wgsl) splits each 128-element state column across eight lanes. Each lane holds 16 values in FP32. It loads two rows ahead and updates the state in token order. Parallel reductions change the summation order, so generated tokens can differ from earlier builds. The `prompt_delta_parity` fixture compares sampled columns against an FP64 recurrence and checks all output and state values against the serial GPU calculation.

Other configurations process one column per thread. The verifier journals recurrent updates so the engine can commit only the accepted prefix. Speculative verification and single-row decode use separate kernels from the two-row prompt path.

Run the convolution and DeltaNet comparisons on synthetic inputs, then check [full-model retrieval](../benchmarks/cold.md#long-document-spot-checks) with the intended KV precision. The synthetic tests exercise individual kernels and cannot establish stability over all 40 layers.

```sh
cargo test --release --locked --lib -- --ignored --nocapture --test-threads=1 tiled_conv_matches_serial prompt_delta_parity
```

## Profiling

Use `native --profile` to include per-stage timings and byte counts in the JSON report. In the native console, enable **Chat → Settings → Profile stages** before sending a message. Open **Requests → Profile** on that request. The equivalent JSON option for `POST /api/runs` is `"profile": true`. Profiling defaults to off.

GPU durations use timestamp queries where supported. The host's wait and readback time includes pending GPU work. Adding the GPU and host totals would double-count time. Transfer preparation measures the host's work to fill staging memory. Transfer byte counts exclude timestamp diagnostics. An adapter without timestamp support still reports host timings and counters.

Use `native --profile-host` to keep pass grouping and recording ahead while measuring host waits and uploads. Its embedding timer covers CPU packing and queue writes. Expansion runs later on the GPU. For a breakdown within grouped passes, `cargo test --release --locked --lib resident_timeline -- --ignored --nocapture` takes nine samples per window size and reports median microseconds per dispatch group. This diagnostic needs the model, DFlash, in-pass timestamp support and enough memory for every expert. Use a separate unprofiled run for throughput.

The standard prefill path reuses each decoded vector of weights across four tokens. Up to 768 prompt tokens share a routing readback per CPU-scheduled layer when storage limits allow. The engine automatically lowers the batch ceiling for smaller storage bindings. The scratch buffer occupies about 392 MiB with 768 rows. `--prefill-batch N` limits tokens scheduled per batch within that allocation. Each request can verify up to eight rows. Multi-slot engines reserve up to 32 rows across requests, increasing scratch by about 22.73 MiB at the same prefill capacity. Smaller storage bindings can reduce this ceiling to 24, 16 or eight.
