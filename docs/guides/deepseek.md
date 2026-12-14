# DeepSeek-V4.1-Flash block checks

[Documentation](../README.md) · [Model coverage](models.md) · [Rust implementation](../../src/deepseek/)

`deepseek-block` runs blocks 0 through 19 of the 40-block [DeepSeek-V4.1-Flash-1017 text backbone](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json). It returns four residual streams per input token. It cannot generate text, serve requests or measure full-model throughput.

## Run the check

Use the project root, a Vulkan adapter and a Python environment for preparing and checking the weights. The Rust executable runs independently after preparation.

```sh
python -m pip install numpy==2.0.2 ml_dtypes==0.5.4 tokenizers==0.22.2
python tools/fetch_deepseek_block.py
cargo run --release --locked -- deepseek-block --output artifacts/deepseek41/replay.json
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --isolate --wide-qk
```

The [downloader](../../tools/fetch_deepseek_block.py) requests specific byte ranges from the pinned checkpoint on Hugging Face. It verifies [SHA-256 checksums](../../tools/deepseek41.sha256) before publishing or reusing each slice. The default fixture occupies about 10.75 GB under `artifacts/deepseek41`. It covers the beginning-of-sequence token and `Hello world!` (IDs `0,19923,2058,3`). The router scores all 384 experts. The fixture includes the union of 371 layer-specific experts selected during GPU and CPU checks of this sequence. Missing weights cause an error.

- Use a new filename on each run. The CLI refuses to overwrite an existing output. Without `--output` it prints only a JSON summary.
- Choose the same `--layers` value from 1 through 20 for the downloader, executable and reference checker. For a smaller check, three blocks take about 1.65 GB and eight take about 4.27 GB. Use `--dir PATH` consistently for a different directory.
- The block check accepts up to 1,026 token IDs via `--ids`. This diagnostic limit reaches the first 513 completed pairs and keeps the intermediate data bounded. Other sequences may require different experts and Engram rows. The loader also accepts original Safetensors shards 2 through 22, 47 and 48 with a prepared `engram-map.bin` for the 20-block run. Only sliced files have been tested. Leave all source files unchanged during a run.

## Execution

The implementation follows the official [model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py), [quantization kernels](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/kernel.py) and [Engram hashing](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/engram.py). It reads the original weight encoding. [Basalt’s DeepSeek packs](https://github.com/jesdga95/basalt/blob/main/docs/models/deepseek41.md) use a separate format.

| Component | Work performed |
| --- | --- |
| [WGSL kernels](../../src/deepseek/block.wgsl) | Packed FP8 and MXFP4 projections with power-of-two scales, BF16 and FP32 projections, 64-head attention with a 128-token rolling window and a learned sink |
| Routing | Select six of 384 candidates by biased square-root softplus scores. Rust normalizes the six unbiased scores in FP64 before rounding the multipliers to FP32. Add one shared expert |
| [Rust host](../../src/deepseek/math.rs) | RMS normalization, rotary positions, activation rounding, clamped SwiGLU and four-stream mixing with 20 Sinkhorn iterations. Each sublayer passes its input mixing coefficients to the next |
| [Engram](../../src/deepseek/engram.rs) | Hash two-, three- and four-token sequences in blocks 1 and 14. Read 96 rows from each 101 GB table for this replay. Compute four keys and one value in five GPU projections and gate each residual stream |
| [Compressed attention](../../src/deepseek/compression.rs) | Pool each completed token pair with learned channel gates. Rotate the latent at the first position of its pair using YaRN. Pack 512 values into 256 bytes of E2M1 and 32 bytes of E4M3 scales |
| Index selection | Score each available key with 32 query heads using FP4-rounded values. Keep at most 512 entries, sorted by position. The shader reads selected packed rows and the local window in 64-row tiles with one online softmax |
| Expert cache | Size the cache from the adapter memory budget after loading one block. When telemetry is unavailable, allow six experts. Load on demand and evict the least recently used expert first |

This diagnostic reads intermediate results back to the host between GPU passes. The elapsed time covers each block’s token loop, including expert uploads. It excludes initial shader and block setup.

### Two Engram tables

Blocks 1 and 14 share the normalized token map. Each table has its own hash multipliers, key and value projections, and 24 disjoint buckets. Block 14 takes the next 24 primes after block 1’s buckets and starts its row offsets at zero. The loader checks the original table shapes against 384,006,168 and 384,016,682 rows respectively. The [fixture builder](../../tools/fetch_deepseek_block.py) derives the layout independently from each layer’s PCG64 seed and verifies the downloaded slices.

### Stream mixing and routing precision

The [WGSL reduction](../../src/deepseek/block.wgsl) handles the 20,480-term stream projections and the 5,120-term router logits. A BF16 input has eight significant bits and each weight has at most 24, so a single mantissa product fits in 32 bits. The shader finds the largest exponent per row, aligns products into a 48-bit window and adds three signed 16-bit digits in 32-bit accumulators. At the maximum width each digit sums to at most 20,480 × 65,535 in magnitude. Bits below the window are discarded.

The [Rust host](../../src/deepseek/device.rs) reconstructs the result in FP64. Mixing projections stay wide through RMS normalization. Router logits round to FP32 for ranking. The shader uses a series expansion for small softplus terms to preserve close scores. This path reads each matrix twice and returns five words per row. It trades extra work for accuracy on these small projections. It requires no GPU FP64 support. The larger packed expert and attention projections retain their FP32 reductions.

## Sharing and replacing the compressed history

| Source | Read-only consumers | Four-token upload |
| ---: | --- | ---: |
| 2 | 3–7 | 592 bytes |
| 8 | 9–13 | 592 bytes |
| 14 | 15–19 | 592 bytes |

Each [source](../../src/deepseek/compression.rs) packs two 288-byte rows and four 32-bit indices for the four-token replay. The [GPU buffer](../../src/deepseek/shared.rs) holds the compressed rows followed by one list of selected row IDs per token. At offset `p` the query can see at most `floor((p+1)/2)` completed pairs. The shader reads only that position’s list even when later rows exist.

Blocks 8 and 14 reuse the allocation after the previous consumer group finishes. Each source resets visibility to zero and writes its own rows and index lists in queue order. Each consumer checks the source ID and requires a complete history. The compressor, index projections and temporary index keys are released after each source finishes. Queries, the 128-token local window and attention sinks remain specific to each block.

Only blocks 2, 8 and 14 include compressed traces in the JSON. The `shared_attention` reports show 1,776 bytes uploaded across three sources and zero additional bytes for all 15 consumers. These counts exclude weights, activations and local KV traffic.

## Validation on the Radeon RX 9070 XT

The replay uses wgpu over Vulkan, portable FP32 arithmetic and integer unpacking. Only this adapter has been tested for the three groups.

**Does sharing change the result?** The [GPU replay test](../../src/deepseek/mod.rs) rebuilds each consumer’s source in a fresh cache from the same inputs. All 15 consumers match exactly on attention, ordered expert IDs, routing weights, next mixing coefficients and output streams. Rebuilding transfers an additional 8,880 bytes of shared state. A single expert slot (`--expert-cache-mib 18`) also reproduces the results from automatic cache sizing.

**Can a token see a future pair?** The four tokens see 0, 1, 1 and 2 compressed rows. The one-token and three-token prefixes reproduce the corresponding outputs in all 20 blocks. [Synthetic GPU tests](../../src/deepseek/compression.rs) check that the same buffer hides old rows at the handoff, read positions in reverse, vary the local window by consumer and check the top 512 out of 513 keys across softmax tiles.

```sh
cargo test --release --locked --lib -- --ignored --test-threads=1 deepseek_window_and_router deepseek_block_replay deepseek_shared_history_keeps_per_token_indices deepseek_sparse_selection_and_tiled_softmax deepseek_control_projection_accuracy deepseek_signed_reduction_preserves_cancellation --nocapture
```

### Fixed-input projection accuracy

The [projection test](../../src/deepseek/weights.rs) uses the same four token embeddings and block 0 weights for both reductions. For each mixing projection, each embedding is repeated across four input streams. The table gives relative L2 error across all unnormalized dot products against a CPU FP64 sum, before any subsequent rounding or routing.

| Projection | Ordinary FP32 | Fixed point |
| --- | ---: | ---: |
| Attention stream mixing | 5.00 × 10⁻⁸ | 2.76 × 10⁻¹⁵ |
| Feed-forward stream mixing | 7.52 × 10⁻⁸ | 8.17 × 10⁻¹⁵ |
| Expert router | 5.30 × 10⁻⁸ | 0 on these inputs |

### Independent block checks

The [NumPy checker](../../tools/check_deepseek_block.py) requires exact ordered expert IDs and selected positions. It enforces a 0.5% relative L2 limit per token for routing weights, attention, next mixing coefficients and residual streams, and also checks compressed rows and index scores. With `--isolate`, each block receives the preceding GPU output and each consumer receives its source’s independently checked history.

The command at the top of the guide uses `--wide-qk`. It accumulates each query/key dot in FP64 on the CPU and rounds to FP32 before scaling. GPU arithmetic and the tolerance stay unchanged. All 480 ordered expert selections match. The table gives maximum errors across all four tokens and all blocks in each group.

| Blocks | Attention error | Stream error |
| --- | ---: | ---: |
| 0–1 | 0.0212% | 0.0503% |
| 2–7 | 0.00846% | 0.112% |
| 8–13 | 0.0248% | 0.0646% |
| 14–19 | 0.0797% | 0.0673% |

With the original FP32 query/key dot, isolated checks **fail** in blocks 6 and 12. Stream errors reach 0.532% and 0.722% respectively. The CPU and GPU sum the 512 products in different orders, and a small score change can cross a BF16 rounding boundary before the output projections. The following commands reproduce the two failures separately.

```sh
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --isolate
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --isolate --from-block 12
```

### Accumulated drift

The chained comparison carries the CPU outputs forward. It still **fails** with wide query/key accumulation. Starting from the embedding, block 2 reaches 2.13% attention error and 1.48% stream error. Starting with the GPU output from block 13, blocks 14 and 15 pass, then experts 191 and 202 exchange rank on the fourth token at block 16. The compressed rows and index lists match at that failure.

```sh
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --wide-qk --diagnose
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --wide-qk --from-block 14 --diagnose
```

`--diagnose` substitutes one CPU field at a time into the isolated replay. At block 16, using GPU routing weights for the preceding CPU experts reduces differing stream values on the second token from 689 to 4. The third token still differs in 415 values. These probes preserve the failure status. Accurate individual projections and cache reuse do not establish chained agreement.

## Remaining work

Block 20 introduces a ratio-one compressor and candidate selection. Later layers refresh the index independently of the compressed KV source. Full-model validation requires resolving chained accuracy and checking logits and generation against an upstream run. Vision and DSpark remain outside this check.
