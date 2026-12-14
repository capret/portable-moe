# DeepSeek-V4.1-Flash block checks

[Documentation](../README.md) · [Model coverage](models.md) · [Rust implementation](../../src/deepseek/)

`deepseek-block` runs blocks 0 through 23 of the 40-block [DeepSeek-V4.1-Flash-1017 text backbone](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json). It returns four residual streams per input token. It cannot generate text, serve requests or measure full-model throughput.

## Run the check

Use the project root, a Vulkan adapter and a Python environment for preparing and checking the weights. The Rust executable runs independently after preparation.

```sh
python -m pip install numpy==2.0.2 ml_dtypes==0.5.4 tokenizers==0.22.2
python tools/fetch_deepseek_block.py
cargo run --release --locked -- deepseek-block --output artifacts/deepseek41/replay.json
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --ordered --wide-qk --exact
```

The [downloader](../../tools/fetch_deepseek_block.py) requests specific byte ranges from the pinned checkpoint on Hugging Face. It verifies [SHA-256 checksums](../../tools/deepseek41.sha256) before publishing or reusing each slice. The default fixture occupies about 12.90 GB under `artifacts/deepseek41`. It covers the beginning-of-sequence token and `Hello world!` (IDs `0,19923,2058,3`). The router scores all 384 experts. The fixture includes the union of 449 layer-specific experts selected during GPU and CPU checks of this sequence. Missing weights cause an error.

- Use a new filename on each run. The CLI refuses to overwrite an existing output. Without `--output` it prints only a JSON summary.
- Choose the same `--layers` value from 1 through 24 for the downloader, executable and reference checker. For a smaller check, three blocks take about 1.65 GB and eight take about 4.27 GB. Use `--dir PATH` consistently for a different directory.
- The block check accepts up to 1,026 token IDs via `--ids`. This diagnostic limit reaches the first 513 completed pairs and keeps the intermediate data bounded. Other sequences may require different experts and Engram rows. The loader also accepts original Safetensors shards 2 through 26, 47 and 48 with a prepared `engram-map.bin` for the 24-block run. Only sliced files have been tested. Leave all source files unchanged during a run.

## Execution

The implementation follows the official [model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py), [quantization kernels](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/kernel.py) and [Engram hashing](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/engram.py). It reads the original weight encoding. [Basalt’s DeepSeek packs](https://github.com/jesdga95/basalt/blob/main/docs/models/deepseek41.md) use a separate format.

| Component | Work performed |
| --- | --- |
| [WGSL kernels](../../src/deepseek/block.wgsl) | Packed FP8 and MXFP4 projections with power-of-two scales, BF16 and FP32 projections, 64-head attention with a 128-token rolling window and a learned sink |
| Routing | Rust computes unbiased square-root softplus scores once. WGSL ranks all 384 with the learned bias. Rust divides each of the six winning scores by their sum before multiplying by 1.5, with separate FP32 rounding. Accumulate the six routed outputs in ascending expert ID order in FP32, add the shared expert last and round to BF16 |
| [Rust host](../../src/deepseek/math.rs) | RMS normalization, rotary positions, activation rounding, clamped SwiGLU and four-stream mixing with 20 Sinkhorn iterations. Each sublayer passes its input mixing coefficients to the next |
| [Engram](../../src/deepseek/engram.rs) | Hash two-, three- and four-token sequences in blocks 1 and 14. Read 96 rows from each 101 GB table for this replay. Compute four keys and one value in five GPU projections and gate each residual stream |
| [Compressed attention](../../src/deepseek/compression.rs) | Blocks 2, 8 and 14 pool pairs with learned channel gates. Block 20 projects one latent per token. Rotate the normalized latent at its first token using YaRN. Pack 512 values into 256 bytes of E2M1 and 32 bytes of E4M3 scales |
| Index selection | Score each available key with 32 query heads using FP4-rounded values. Keep at most 512 entries, sorted by position. The shader reads selected packed rows and the local window in 64-row tiles with one online softmax |
| Expert cache | Size the cache from the adapter memory budget after loading one block. When telemetry is unavailable, allow six experts. Load on demand and evict the least recently used expert first |

This diagnostic reads intermediate results back to the host between GPU passes. The elapsed time covers each block’s token loop, including expert uploads. It excludes initial shader and block setup.

### Two Engram tables

Blocks 1 and 14 share the normalized token map. Each table has its own hash multipliers, key and value projections, and 24 disjoint buckets. Block 14 takes the next 24 primes after block 1’s buckets and starts its row offsets at zero. The loader checks the original table shapes against 384,006,168 and 384,016,682 rows respectively. The [fixture builder](../../tools/fetch_deepseek_block.py) derives the layout independently from each layer’s PCG64 seed and verifies the downloaded slices.

### Numerical precision

The [WGSL reduction](../../src/deepseek/block.wgsl) handles packed FP8 and MXFP4 projections, query/key scores, stream projections and router logits. It finds the largest exponent, aligns products in a 48-bit window and sums three signed base-65,536 digits in 32-bit accumulators. The maximum width is 20,480 terms, so even 20,480 × 65,535 fits in a signed 32-bit integer. Bits below the alignment window are discarded.

Packed projections and attention scores cancel opposing terms in integer arithmetic and round the resulting sum to FP32 using ties to even. Both local and compressed keys use this path. For stream mixing and routing the shader returns five words per row and [Rust](../../src/deepseek/device.rs) reconstructs the sum in FP64. This approach reads operands twice. It trades work for accuracy and uses no GPU FP64, subgroup operations or vendor extensions.

## Compressed history and candidate selection

| Source | Compression ratio | Read-only consumers implemented | Rows | Selected indices | Four-token upload |
| ---: | ---: | --- | ---: | ---: | ---: |
| 2 | 2 | 3–7 | 2 | 4 | 592 bytes |
| 8 | 2 | 9–13 | 2 | 4 | 592 bytes |
| 14 | 2 | 15–19 | 2 | 4 | 592 bytes |
| 20 | 1 | 21–23 | 4 | 10 | 1,192 bytes |

The [shared GPU buffer](../../src/deepseek/shared.rs) stores 288-byte rows followed by a list of 32-bit row IDs for each query. At offset `p`, only the first `floor((p+1)/ratio)` rows are visible. Blocks 8 and 14 reuse the allocation after the previous group finishes. Block 20 grows it to fit one row per token. Each handoff resets visibility before the new source publishes any rows. Local windows and attention sinks stay private to each block.

The four source traces include compressed rows, visible index scores and selected indices. The `shared_attention` reports count 2,968 bytes uploaded by the sources and zero by the 18 consumers. This excludes weights, local KV, temporary keys and activations.

Block 20 bypasses the pairing gate. It rounds its projection to BF16, normalizes it and derives the index key before rotating and packing the latent. GPU scores feed two independent selections on the Rust host.

- Block 20 selects up to 512 visible positions by score and sorts them by position. Blocks 21–23 use these same selections and packed KV rows. They compute their own queries, local attention and output projections.
- For the next indexer at block 24, each group of eight visible positions scores its maximum. The newest group is always retained, including a partial group. The remaining slots go to the highest scores up to a total of 2,048 groups, with earlier IDs winning ties. The `candidate_blocks` trace stores sorted group IDs per query. Consumers must still apply the query’s causal limit to the last group.

## Validation on the Radeon RX 9070 XT

The replay uses wgpu over Vulkan. Only this adapter has been tested for the 24-block replay.

The [GPU replay test](../../src/deepseek/mod.rs) rebuilds each consumer’s source in a fresh cache from the same inputs. All 18 consumers match exactly on attention, ordered expert IDs, routing weights, next mixing coefficients and output streams. Rebuilding transfers an extra 12,456 bytes. A single expert slot (`--expert-cache-mib 18`) reproduces the results from automatic cache sizing. One-token and three-token prefixes reproduce the corresponding outputs in all 24 blocks.

A 513-row Vulkan test checks all three ratio-one consumers with distinct local values. They read the last, second and first selections in reverse order. All candidate groups survive at this length, but the final selection excludes row zero. This distinguishes the top-512 selections from the broader candidate groups.

The checkpoint replay is limited to 1,026 tokens, so it cannot exercise the candidate budget. A [synthetic Vulkan test](../../src/deepseek/compression.rs) scores 16,385 positions across 2,049 groups. It verifies that the weakest complete group is excluded, that the newest partial group survives despite a lower score, and that direct top-512 selection remains independent.

```sh
cargo test --release --locked --lib -- --ignored --test-threads=1 deepseek_ --nocapture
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

- `--ordered` follows the operation order in the pinned model for RMS normalization, residual mixing, expert weighting and summation. It evaluates exponentials and softplus with extra precision, then rounds them to FP32. The reciprocal RMS is applied before the learned weight, and division by the expert score sum precedes multiplication by the routing scale.
- `--wide-qk` sums CPU query/key dots in FP64 and rounds to FP32 before scaling. Other long projections and the ordered RMS reduction also use wide CPU accumulation by default.
- `--exact` additionally requires all reported numerical arrays to match after parsing the JSON back to FP32. The normal checks still require exact ordered expert IDs, positions and candidate groups, plus a relative L2 limit of 0.5% per token. JSON decimal formatting can produce a small nonzero relative error even when the FP32 values agree.

On the RX 9070 XT all 24 blocks pass in one chain. All 576 ordered expert IDs and weights, 384 next mixing coefficients, 491,520 attention values and 1,966,080 residual stream values agree at FP32 precision. Compressed rows, index scores, top positions and candidate groups also agree. There are no intermediate GPU inputs to the CPU calculation.

The comparison is specific to the four-token checkpoint replay and this reference arithmetic. It does not establish equivalence to a full upstream run. The original NumPy arithmetic remains available. With wide query/key sums, its isolated checks pass on all 24 blocks. Its chained run diverges at block 3. The different order of normalization and scaling, BLAS reductions and rounded scalar functions can change a BF16 tie and subsequently the FP8 inputs of an entire group. These commands reproduce both checks.

```sh
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --wide-qk --isolate
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --wide-qk --diagnose
```

## Remaining work

Block 24 needs a new query indexer that uses block 20’s index keys and candidate groups. Its top positions will change while KV ownership stays with block 20. Full-model validation requires the remaining backbone blocks, final logits and independent generation checks. Vision and DSpark remain outside this replay.
