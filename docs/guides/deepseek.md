# DeepSeek-V4.1-Flash replay and incremental decoding

[Documentation](../README.md) · [Model coverage](models.md) · [Rust implementation](../../src/deepseek/)

`deepseek-block` runs all 40 blocks (0–39) of the [DeepSeek-V4.1-Flash-1017 text backbone](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json). It returns four residual streams per input token. `deepseek-head` uses that saved trace and the checkpoint’s output weights to predict one next token on the CPU. `deepseek-decode` runs greedy incremental decoding on CPU or wgpu from a trace or token IDs. The sliced checkpoint supports one fixed continuation. DeepSeek serving remains open.

## Run the check

Use the project root, a Vulkan adapter and a Python environment for preparing and checking the weights. The Rust executable runs independently after preparation.

```sh
python -m pip install numpy==2.0.2 ml_dtypes==0.5.4 tokenizers==0.22.2
python tools/fetch_deepseek_block.py
cargo run --release --locked -- deepseek-block --output artifacts/deepseek41/replay.json
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --ordered --wide-qk --exact
```

The last command runs entirely on the CPU. Reuse a saved trace to repeat the numerical comparison without invoking Vulkan. To space GPU work out when creating a new trace, add `--dispatch-pause-ms 10` to `deepseek-block`. It waits after every completed compute readback, including the individual expert projections. The default is zero. The JSON reports `dispatch_pause_ms` and includes these waits in `elapsed_ms`. Pauses can reduce sustained activity. Individual dispatch sizes, peak power and VRAM requirements remain uncontrolled by this option.

The [downloader](../../tools/fetch_deepseek_block.py) requests specific byte ranges from the pinned checkpoint on Hugging Face. It verifies [SHA-256 checksums](../../tools/deepseek41.sha256) before publishing or reusing each slice. The default fixture occupies about 21.70 GB under `artifacts/deepseek41`. It covers the beginning-of-sequence token and `Hello world!` (IDs `0,19923,2058,3`). The router scores all 384 experts. The fixture includes 771 layer-specific expert slices covering the routes seen in CPU and GPU checks of this sequence. Missing weights cause an error.

- Use a new filename on each run. The CLI checks for an existing output before starting inference and refuses to overwrite it. Without `--output` it prints only a JSON summary.
- Choose the same `--layers` value from 1 through 40 for the downloader, executable and reference checker. For a smaller check, three blocks take about 1.64 GB and eight take about 4.26 GB. Use `--dir PATH` consistently for a different directory.
- The block check accepts up to 1,026 token IDs via `--ids`. This diagnostic limit reaches the first 513 completed pairs and keeps the intermediate data bounded. Other sequences may require different experts and Engram rows. The loader also accepts original Safetensors shards 2 through 42, 47 and 48 with a prepared `engram-map.bin` for the 40-block run. Only sliced files have been tested. Leave all source files unchanged during a run.

### Predict one token from a saved trace

With a complete 40-block trace, these steps need no GPU. The first command retrieves the [original shard 43](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/model-00043-of-00048.safetensors) (1.32 GB) containing only the final RMS normalization and BF16 vocabulary matrix. The last command independently recomputes the full reference from token embeddings.

```sh
python tools/fetch_deepseek_block.py --head-only
cargo run --release --locked -- deepseek-head --input artifacts/deepseek41/replay.json --output artifacts/deepseek41/logits.json
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --head artifacts/deepseek41/logits.json --ordered --wide-qk --exact
```

The [Rust head](../../src/deepseek/head.rs) checks the layer order, model revision and input IDs, then combines the last token’s four streams with block 39’s final mixing coefficients. It rounds to BF16, applies RMS normalization and reads the vocabulary matrix one row at a time from a memory map. The projection uses FP64 accumulation and rounds each logit to FP32. The command prints the highest scoring token ID and score. The optional output file stores all 129,280 logits. Keep the shard unchanged while the command runs.

For the four-token fixture, the greedy prediction is token `513`, which the pinned tokenizer decodes to a space followed by `by`. Its logit is 22.19428. All 129,280 FP32 logits match the ordered NumPy calculation starting from the input embeddings. A separate FP32 BLAS projection using the same normalized vector selects the same ID, with a relative L2 difference of 1.31 × 10⁻⁷ from the wide projection. This is one raw continuation of `Hello world!`, without a chat template.

### Incremental decoding

The [Rust decoder](../../src/deepseek/incremental/) runs one token at a time. The default `--backend cpu` uses a single CPU thread and opens no adapter. Choose either a saved 40-block trace or a sequence of token IDs. The following commands use the fixed four-token prompt and generate two tokens.

The base fixture occupies 21.70 GB. The head adds 1.32 GB, and the two-prediction extension adds 2.37 GB for a total of 25.39 GB. To prepare three through five predictions, add `--decode-tokens N` to the `--decode-only` command. Five predictions require 31.31 GB total. The downloader verifies and reuses any existing slices.

```sh
python tools/fetch_deepseek_block.py
python tools/fetch_deepseek_block.py --head-only
python tools/fetch_deepseek_block.py --decode-only
```

To start from token IDs without using a GPU at any stage, run the decoder from the project root.

```sh
cargo run --release --locked -- deepseek-decode --ids 0,19923,2058,3 --max-new-tokens 2 --output artifacts/deepseek41/from-ids.json
```

To reuse an existing replay, pass its JSON file instead. The decoder reads the trace one block at a time, checks the input IDs and revision, and rebuilds the local and compressed history for the prefix. This avoids recomputing the prompt’s attention queries and expert outputs. With a single requested token it skips cache restoration entirely.

```sh
cargo run --release --locked -- deepseek-decode --input artifacts/deepseek41/replay.json --max-new-tokens 2 --output artifacts/deepseek41/resumed.json
```

Both modes emit `[513, 14980]`, the raw continuation ` by admin`. The first prediction becomes the input to all 40 blocks at position four. The decoder selects the next token from the resulting logits. It stops at EOS (ID 1) or the requested number of new tokens. The last predicted token does not need to be evaluated.

- Each feedback position needs a token embedding, 24 hashed rows in each Engram table and previously absent experts. Two predictions require 126 additional experts and five predictions require 441. The downloader groups these by the first position that needs them. Only the weights needed for this continuation are prepared. Rust computes every route and greedy token independently. Original complete shards remain untested.
- Each layer keeps its last 128 local rows. KV owners keep their compressed rows, index keys and any unfinished pair. The CPU cache retains decoded FP4 values. Each index refresh uses the current query only. When every position fits within the 512-entry selection, the ordered prefix is known without computing the scores.
- CPU projections read packed weights directly from memory maps, with FP64 accumulation for the long dots. The attention denominator sums adjacent pairs in FP32. Engram computes its two mean squares in FP32 before applying the reciprocal standard deviations to the wide signed dot.
- The diagnostic limit is 1,026 evaluated positions, including the input. Omit `--output` to avoid retaining per-step logits and intermediate activations. The optional JSON grows by several MB per generated token.

Check a saved result with an independent full causal pass. The NumPy checker computes all positions from the embeddings and verifies each greedy choice against that prefix. It compares the new positions’ attention, residual streams, mixing coefficients, expert IDs and weights in every block. It also checks all 129,280 logits per step. A trace-based first step only has logits because the prompt was already evaluated.

```sh
python tools/check_deepseek_block.py --decode artifacts/deepseek41/from-ids.json --ordered --wide-qk --exact
```

The two CPU input modes agree on the first two predictions, including all 258,560 FP32 logits. The [longer check](#incremental-results) uses token IDs for both CPU and wgpu.

### Incremental wgpu decoding

For a paced two-prediction GPU check, reuse the saved replay and CPU result above. The first prediction runs the vocabulary head. The second feeds ID 513 through all 40 blocks and runs the head again. The checker reads only the two result files and requires equality at FP32 precision, including nonwinning logits.

```sh
cargo run --release --locked -- deepseek-decode --backend wgpu --input artifacts/deepseek41/replay.json --max-new-tokens 2 --weight-cache-mib 256 --dispatch-pause-ms 25 --output artifacts/deepseek41/wgpu.json
python tools/check_deepseek_block.py --decode artifacts/deepseek41/wgpu.json --cpu-reference artifacts/deepseek41/resumed.json
```

- **Workload.** The default 25 ms pause is charged per dispatch. After each batch completes and any mapped output is released, the host sleeps for the combined pause. A four-dispatch batch sleeps for 100 ms. Paced batches handle up to 10 MiB of weights and 8,388,608 matrix elements. This limits sustained activity without enforcing a power or temperature limit. Using `--ids` also runs every prompt position on the selected backend and takes more work. Compare traces with matching input modes so they cover the same blocks.
- **Persistent state.** Rust reconstructs prefix KV once on CPU from the replay and writes it to the device. Each block appends one row to its own ring and reads in chronological order after wraparound. Blocks 2, 8, 14 and 20 own separate [device buffers](../../src/deepseek/incremental/resident.rs) for packed KV, index keys and the current selection. Index refreshes update IDs in place. Unfinished pairs stay on the host. A one-prediction replay skips cache construction.
- **Computation.** WGSL runs the projections including Engram, mixing, routing, packed experts and the vocabulary head. It computes attention, ranks experts and scores index keys when selection is necessary. Attention RMSNorm, rotary transforms, residual updates and expert activations run on the GPU. Rust handles embedding lookups, Engram gates, rotary factor generation, compressed row packing, index selection, mixing coefficients and greedy selection.

#### Attention and residual streams

The [incremental attention path](../../src/deepseek/device/transform.rs) keeps query projections, local KV, all 64 attention heads and both output projections on the device. The [WGSL transforms](../../src/deepseek/transform.wgsl) use FP32 and 32-bit integers without vendor extensions.

1. One workgroup collapses the four input streams with the previous sublayer’s coefficients, rounds to BF16 and applies RMSNorm. The local KV and query projections share the quantized result. The normalized KV row is rotated and quantized directly into its ring slot.
2. Rust prepares 32 pairs of sine and cosine values with the CPU reference’s RoPE or YaRN frequencies. The GPU rotates the last 64 channels of each head and applies the inverse rotation before the grouped output projection. The compressor and sparse indexer use the same normalization and rotation kernels. KV owners still return their normalized token to Rust. Queries beyond the dense prefix also return the query latent for index selection.
3. After the attention output projection, one dispatch expands the attention update across four streams, collapses the new streams and applies feed-forward RMSNorm. It preserves the intermediate BF16 rounding points. The host reads the attention result, streams and normalized router input together. The expert pass uses a device copy of those streams for its final update.

For RMSNorm, the shader aligns squared values in a 48-bit window and reduces the integer digits across 128 lanes. It keeps the stabilization constant at this precision too. The adapter’s reciprocal square root gives an initial estimate. Integer comparisons at adjacent FP32 midpoints refine it before the learned weight is applied. [Offline tests](../../src/deepseek/device/transform/tests.rs) compare the arithmetic against the CPU for all four vector widths.

#### Expert execution

The [wgpu expert path](../../src/deepseek/device/experts.rs) keeps the normalized, FP8-quantized block input on the GPU. The router ranks all 384 experts. A [bounded reader pool](../../src/deepseek/incremental/prefetch.rs) reads only the six selected experts, skipping fully resident ones. It can overlap remaining reads with GPU submissions. Six reusable host buffers hold at most 19 MiB each. Sliced checkpoints use ordinary file reads. The original shard path gathers only the selected tensor ranges from memory maps. Both preserve the checkpoint's FP4 weights and E8M0 scales.

1. The GPU processes routed experts in ascending ID order. In unpaced mode it handles one full matrix per dispatch, with 2,304 output rows for gate and up and 5,120 for down. Paced mode uses smaller chunks.
2. The [routed FP4 shader](../../src/deepseek/expert_fp4.wgsl) uses the common power of two of each 32-value activation group. Integer coordinates recover the quantized input exactly. Twice an E2M1 weight has magnitude at most 12. Even with 262,144 activation units, the absolute sum of 32 products fits in a signed 32-bit integer. The shader aligns 72 or 160 tile sums in a 48-bit window, reducing how often it decodes and aligns individual weights.
3. Gate and up outputs round to BF16. The [activation shader](../../src/deepseek/block.wgsl) uses a 256 KiB SiLU table indexed by BF16 gate bits, applies the route weight, then rounds to BF16 and quantizes the hidden units to FP8. It writes integer coordinates for the down projection at the same time.
4. Each down projection adds a BF16-rounded result into the FP32 sum. The shared FP8 expert runs last, rounds the final sum to BF16 and passes it to the residual expansion kernel. Rust reads back four updated streams.

#### Projection batches and weight reuse

For projections with host inputs, [projection batches](../../src/deepseek/device/chunks.rs) share one activation upload and one uniform buffer across chunks of the same input group. Each dispatch copies its output to a distinct range of the staging buffer. The host submits the batch once and maps that buffer once. A short final chunk uses the same input as the full chunks. Paced batches contain up to four dispatches. `--dispatch-pause-ms 0` removes the sleep and allows up to eight dispatches and 32 MiB of matrix data per batch.

The [weight cache](../../src/deepseek/device/cache.rs) lasts for one generation. It reserves space for the driver and desktop, then uses at most three quarters of the remaining adapter headroom for retained weights and scales. `--weight-cache-mib` can only lower this ceiling. Zero or missing startup telemetry selects streaming. KV, temporary allocations and staging are separate.

- The head gets space only when it repeats. If blocks repeat too, the head receives up to one third of the allowance, capped at its own size. Always-used block weights get priority on the first pass.
- The unpaced schedule reserves all three FP4 matrices of a routed expert together, starting on its second visit. Scores halve every 16 positions. More frequent routes can displace less frequent ones. When scores tie, a new request can replace a route unused for the preceding position. The current layer's planned reads stay protected. Before each position, a low memory sample can stop new block admissions and release cold whole experts. Paced execution retains individual chunks on their second use.
- Streamed chunks reuse one device slot per pending projection. The staging belt copies host bytes before the corresponding compute commands on the same queue. The cache never retains those mutable slots.
- The JSON `wgpu.weights` object reports uploaded, reused and resident bytes, with separate counters for routed experts, skipped reads and evictions. These count application payloads and exclude KV, activations, driver overhead and any filesystem caching. `wgpu.staging_bytes` counts reusable device slots only.

The main ideas shared with [Basalt's DeepSeek engine](https://github.com/jesdga95/basalt/blob/main/docs/models/deepseek41.md) are keeping frequently used weights close to the GPU and overlapping storage reads with computation. This implementation uses portable WGSL, the checkpoint's packing and the operating system's file cache. It has no dedicated pinned RAM expert tier, multi-GPU placement or DSpark draft decoding.

## Execution

The implementation follows the official [model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py), [quantization kernels](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/kernel.py) and [Engram hashing](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/engram.py). It reads the original weight encoding. [Basalt’s DeepSeek packs](https://github.com/jesdga95/basalt/blob/main/docs/models/deepseek41.md) use a separate format.

| Component | Work performed |
| --- | --- |
| [WGSL kernels](../../src/deepseek/block.wgsl) | Packed FP8 and MXFP4 projections with power-of-two scales, BF16 and FP32 projections, 64-head attention with a 128-token rolling window and a learned sink |
| Routing | Rust computes unbiased square-root softplus scores once. WGSL ranks all 384 with the learned bias. Rust divides each of the six winning scores by their sum before multiplying by 1.5, with separate FP32 rounding. The incremental wgpu decoder accumulates expert outputs on the GPU. The block replay and CPU decoder use Rust for the same ordered sum |
| [Rust host](../../src/deepseek/math.rs) | The block replay uses host RMS normalization, rotary transforms and clamped SwiGLU. Both paths compute the mixing coefficients with 20 Sinkhorn iterations on the host. Each sublayer passes its input mixing coefficients to the next |
| [Engram](../../src/deepseek/engram.rs) | Hash two-, three- and four-token sequences in blocks 1 and 14. Read 96 rows from each 101 GB table for this replay. Compute four keys and one value in five GPU projections and gate each residual stream |
| [Compressed attention](../../src/deepseek/compression.rs) | Blocks 2, 8 and 14 pool pairs with learned channel gates. Block 20 projects one latent per token. Rotate the normalized latent at its first token using YaRN. Pack 512 values into 256 bytes of E2M1 and 32 bytes of E4M3 scales |
| Index selection | Score each available key with 32 query heads using FP4-rounded values. Keep at most 512 entries, sorted by position. The shader reads selected packed rows and the local window in 64-row tiles using one softmax maximum across all tiles |
| Expert cache in `deepseek-block` | Size the cache from the adapter memory budget after loading one block. When telemetry is unavailable, allow six experts. Load on demand and evict the least recently used expert first |

The host still reads intermediate streams for coefficient calculation and Engram. In `deepseek-block` the elapsed time covers each block’s token loop, including expert uploads. It excludes initial shader and block setup.

### Two Engram tables

Blocks 1 and 14 share the normalized token map. Each table has its own hash multipliers, key and value projections, and 24 disjoint buckets. Block 14 takes the next 24 primes after block 1’s buckets and starts its row offsets at zero. The loader checks the original table shapes against 384,006,168 and 384,016,682 rows respectively. The [fixture builder](../../tools/fetch_deepseek_block.py) derives the layout independently from each layer’s PCG64 seed and verifies the downloaded slices.

### Numerical precision

The [WGSL reduction](../../src/deepseek/block.wgsl) handles packed FP8 and MXFP4 projections, query/key scores, stream projections and router logits. It finds the largest exponent, aligns products in a 48-bit window and sums three signed base-65,536 digits in 32-bit accumulators. The maximum width is 20,480 terms, so even 20,480 × 65,535 fits in a signed 32-bit integer. Bits below the alignment window are discarded.

Packed projections and attention scores cancel opposing terms in integer arithmetic and round the resulting sum to FP32 using ties to even. Both local and compressed keys use this path. For stream mixing and the block replay router the shader returns five words per row and [Rust](../../src/deepseek/device.rs) reconstructs the sum in FP64. Incremental BF16 projections including the router and vocabulary head only need FP32 outputs. They use the same ties-to-even conversion as packed projections and return one word per row. This general projection path reads operands twice. The incremental routed FP4 path reads each tile once and aligns the tile subtotals. Neither requires GPU FP64, subgroup operations or vendor extensions.

Attention uses a portable FP32 exponential for both the tile weights and the learned sink. It splits the input into multiples of ln(2)/16 and a small remainder. A 16-entry table, a polynomial and a correction in units of the last place reduce rounding error. The [attention tests](../../src/deepseek/compression.rs) reproduce BF16 midpoints from blocks 28 and 39. An error of one FP32 step in the sink or the final division can change the next FP8 projection. Some backends lower division to multiplication by a rounded reciprocal. Within eight FP32 units of a BF16 midpoint, the shader recomputes the quotient for normal operands using integer long division. It rounds to FP32 with ties to even before the BF16 conversion.

## Compressed history and index refreshes

In `deepseek-block`, the [shared GPU buffer](../../src/deepseek/shared.rs) holds 288-byte compressed KV rows and one list of 32-bit position IDs per query. Local windows and attention sinks stay private to each block. For query offset `p` the first `floor((p+1)/ratio)` compressed rows are visible.

The `deepseek-block` report `shared_attention` identifies the KV owner as `source_layer` and the owner of the current position lists as `index_source_layer`. Each indexer chooses up to 512 positions in ascending position order. The next blocks consume its lists until the next refresh.

| Text blocks | KV source | Ratio | Index source | Four-token KV and index uploads |
| --- | ---: | ---: | ---: | ---: |
| 0–1 | Local only | — | — | 0 |
| 2–7 | 2 | 2 | 2 | 592 bytes |
| 8–13 | 8 | 2 | 8 | 592 bytes |
| 14–19 | 14 | 2 | 14 | 592 bytes |
| 20–23 | 20 | 1 | 20 | 1,192 bytes |
| 24–27 | 20 | 1 | 24 | 0 |
| 28–31 | 20 | 1 | 28 | 0 |
| 32–35 | 20 | 1 | 32 | 0 |
| 36–39 | 20 | 1 | 36 | 0 |

Blocks 8 and 14 reuse the allocation once the previous group finishes. Block 20 grows it to fit one row per token. Block 20 projects its index keys from the normalized latent before rotating and packing the KV rows. Its key buffer survives through the last refresh. The four-token replay uploads 2,968 bytes of shared KV and position IDs. The counter excludes weights, local KV, index keys, activations and readback.

### Two levels of selection

1. Block 20 scores all visible rows and uses its own top 512 for attention. Separately, it groups positions by eights and scores each group by its maximum. It retains the newest group, including a partial group, and fills the remaining slots with the highest scores up to a total of 2,048 groups. Ties favor earlier IDs.
2. Blocks 24, 28, 32 and 36 use their own query and weighting projections against block 20’s keys. The GPU scores the causal prefix. Rust restricts selection to block 20’s candidate groups and ranks the eligible positions by the new scores. Positions remain relative to the original KV rows. Each refresh hides stale lists until the new indexer finishes that query.

For the first 512 rows the sorted list always contains the complete prefix, so the block replay skips those refresh writes. Each query beyond that prefix replaces just its 512 IDs (2,048 bytes) and leaves all KV rows and keys in place.

The block replay JSON stores `compressed` at each KV source and `indices` and `index_scores` at every index source. Scores cover the visible positions before filtering. Only block 20 exports `index_keys` and `candidate_blocks` for independent checks.

## Validation on the Radeon RX 9070 XT

### Incremental results

To exercise prefill and all four feedback steps, prepare the extended fixture. The last command recomputes the full eight-position causal sequence using NumPy. No prompt trace or KV is reused.

```sh
python tools/fetch_deepseek_block.py --decode-only --decode-tokens 5
cargo run --release --locked -- deepseek-decode --ids 0,19923,2058,3 --max-new-tokens 5 --output artifacts/deepseek41/cpu-five.json
cargo run --release --locked -- --adapter 0 deepseek-decode --backend wgpu --ids 0,19923,2058,3 --max-new-tokens 5 --dispatch-pause-ms 0 --output artifacts/deepseek41/gpu-five.json
python tools/check_deepseek_block.py --decode artifacts/deepseek41/gpu-five.json --cpu-reference artifacts/deepseek41/cpu-five.json
python tools/check_deepseek_block.py --decode artifacts/deepseek41/gpu-five.json --ordered --wide-qk --exact
```

The generated IDs `[513, 14980, 369, 3122, 223]` decode to ` by admin | Mar `, including a final space. Each of the first four predictions becomes the next input. The two decoders compute all 320 block evaluations. The diagnostic trace saves the 40 blocks of the last prompt position and each subsequent evaluated position.

Both Radeon runs matched the Rust CPU reference on every recorded field. An independent ordered NumPy pass over all eight positions reproduced the first run’s recorded outputs and logits exactly at FP32 precision.

| Compared with Rust CPU | Values | Differences |
| --- | ---: | ---: |
| Full vocabulary logits | 646,400 | 0 |
| Attention output | 1,024,000 | 0 |
| Residual streams | 4,096,000 | 0 |
| Ordered expert IDs and weights | 1,200 of each | 0 |
| Mixing coefficients | 800 | 0 |

#### RX 9070 XT performance

The table reports two release runs per build on Windows with Vulkan. Each trial started from the same token IDs in a fresh process with trace capture and no pacing. Both baseline trials preceded the two runs of the final precision-corrected build. The baseline used `3069feb` with the same timing instrumentation. Both builds used their automatic memory policies. The operating system's file cache was left alone.

| Measure | Baseline | Current |
| --- | ---: | ---: |
| Process time, both trials | 80.25 s, 63.64 s | 30.75 s, 31.14 s |
| Mean time to first prediction inside decoder | 41.97 s | 22.44 s |
| Mean time for four feedback steps | 29.32 s | 7.65 s |
| Decode rate, pooled over eight feedback steps | 0.136 tokens/s | 0.523 tokens/s |
| Weight cache budget | 3.25 GiB | 9.76 GiB |
| Weight and scale uploads per run | 79.00 GB | 39.27 GB |
| Compute dispatches per run | 48,551 | 33,191 |
| Host readbacks per run | 2,403 | 2,403 |

Decode throughput increased by **3.83×** and mean process time fell by **57%**. The current cache skipped 282 of 1,920 routed expert reads per run and replaced 103 resident experts. Routed weights accounted for 30.80 GB of the remaining 39.27 GB of uploads. These gains combine larger adaptive retention, overlapping reads, reusable transfer buffers and the FP4 kernel. The experiment does not isolate their individual effects.

`timing.first_prediction_ms` includes all four prompt positions and the first vocabulary projection. For a saved replay it includes trace loading and KV restoration instead. `timing.decode_ms` records each subsequent feedback step through the head. The decode rate divides the number of feedback steps by their total elapsed time. Paced runs and one-prediction runs omit the rate. `timing.stages` attributes host wall time, including waits, to newly evaluated positions only. These timings exclude device setup, pipeline compilation and writing the trace.

The baseline chose the same token IDs but had a last-block rounding discrepancy on the fifth prediction. The current shader corrects that division. The timing comparison covers one short, fixed continuation on a sliced checkpoint. Disk residency varies between runs. The results do not establish sustained serving throughput or a speed comparison with Basalt.

A separate unpaced two-prediction check with `--weight-cache-mib 0` streamed every weight and reported zero hits. Another check resumed a four-token trace with a 256 MiB cap and 1 ms pacing. Both matched their respective CPU references. The decoder still needs longer tests covering ring wraparound and selection beyond 512 compressed rows.

### Block replay results

The separate `deepseek-block` replay below predates the current Engram and attention reductions. The incremental decoder exercises the current kernels starting from prompt IDs.

A one-token replay reproduced the first position of the four-token trace in all 40 blocks. The [extended GPU test](../../src/deepseek/mod.rs) additionally compares a three-token prefix and an 18 MiB single-expert cache against automatic sizing. It rebuilds the source and, when needed, its independent indexer in a fresh cache for each of the 34 blocks that reuse KV. The expected additional transfer is 31,528 bytes of shared KV and position IDs. The full 40-block stress test remains unverified.

The checkpoint replay accepts up to 1,026 tokens. The measured run uses four. [Synthetic Vulkan tests](../../src/deepseek/compression.rs) exercise the selection boundaries separately.

- At 513 rows, changing the final top-512 list excludes the first KV row. Reading the earliest query still retrieves that row from the same buffer. Only the last position list is rewritten.
- At 16,385 rows, block 20’s candidate budget drops a complete group while retaining the newest partial group. The next query scores the dropped group highest, yet none of those positions reaches the final selection.

To exercise only the two-row rounding case, select its individual Vulkan test. The separate `deepseek_block_replay` test performs multiple full passes and can sustain a high GPU load. The CLI pause option applies to `deepseek-block` and wgpu `deepseek-decode`. It does not affect these Rust tests.

```sh
cargo test --release --locked --lib deepseek_attention_sink_bf16_tie -- --ignored --test-threads=1
```

### Fixed-input projection accuracy

The [projection tests](../../src/deepseek/weights.rs) use block 0 weights and identical inputs for both reductions. The first three rows use all four token embeddings, repeated across four streams for mixing. The packed projections use the FP8-rounded embedding of `Hello`, truncated to the matrix width for both expert outputs. These are isolated dot products. The errors are relative L2 against CPU FP64 sums, before BF16 rounding.

| Projection | Ordinary FP32 | Fixed point |
| --- | ---: | ---: |
| Attention stream mixing | 5.00 × 10⁻⁸ | 2.76 × 10⁻¹⁵ |
| Feed-forward stream mixing | 7.52 × 10⁻⁸ | 8.17 × 10⁻¹⁵ |
| Expert router | 5.30 × 10⁻⁸ | 0 on these inputs |
| FP8 attention query | 4.53 × 10⁻⁸ | 2.47 × 10⁻⁸ |
| FP8 shared expert output | 4.46 × 10⁻⁸ | 2.60 × 10⁻⁸ |
| MXFP4 expert 250 output | 1.58 × 10⁻⁸ | 1.49 × 10⁻⁸ |

All 11,520 packed projection results match FP64 sums rounded to FP32. The ordinary reduction differs on 2,631 of those values.

### Chained numerical checks

The [NumPy checker](../../tools/check_deepseek_block.py) starts with the four token embeddings. It computes its own streams, mixing coefficients, router scores, KV and index selections at every block. Only `--isolate` or a nonzero `--from-block` seeds a block from GPU data.

The check at the top of the guide uses three options.

- `--ordered` follows the decoder’s rounding order for RMS normalization, residual mixing, attention and expert accumulation. It evaluates exponentials and softplus with extra precision, then rounds to FP32. Attention gathers visible keys for each query and sums adjacent pairs in 64-element tiles. Inserting masked columns in a full causal check therefore cannot change the order of the visible sums.
- `--wide-qk` sums CPU query/key dots in FP64 and rounds to FP32 before scaling. Other long projections and the ordered RMS reduction also use wide CPU accumulation by default.
- `--exact` additionally requires all reported numerical arrays to match after parsing the JSON back to FP32. The normal checks still require exact ordered expert IDs, positions and candidate groups, plus a relative L2 limit of 0.5% per token. JSON decimal formatting can produce a small nonzero relative error even when the FP32 values agree.

In the saved RX 9070 XT replay all 40 blocks passed in one chain. All 960 ordered expert IDs and weights, 640 next mixing coefficients, 819,200 attention values and 3,276,800 residual stream values agree at FP32 precision. Compressed rows, index scores, top positions and candidate groups also agree. The independent reference takes no intermediate GPU outputs as inputs.

The comparison is specific to the four-token checkpoint replay and this reference arithmetic. It does not establish equivalence to a full upstream run. The original NumPy arithmetic remains available. With wide query/key sums, its isolated checks pass on all 40 blocks. Its chained run first exceeds the 0.5% limit at block 3, with maximum relative L2 errors of 2.36% for attention and 1.13% for residual streams. The different order of normalization and scaling, BLAS reductions and rounded scalar functions can change a BF16 tie and subsequently the FP8 inputs of an entire group. The second command below is expected to report this failure.

```sh
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --wide-qk --isolate
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --wide-qk --diagnose
```

## Remaining work

Compare the greedy sequence with the upstream model and test more prompts. Verify wgpu prefill from IDs and longer feedback loops against the CPU decoder. GPU performance, long-context validation, serving, vision and DSpark remain open.
