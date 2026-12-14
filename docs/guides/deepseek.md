# DeepSeek-V4.1-Flash block checks

[Documentation](../README.md) · [Model coverage](models.md) · [Rust implementation](../../src/deepseek/)

`deepseek-block` runs blocks 0 through 13 of the 40-block [DeepSeek-V4.1-Flash-1017 text backbone](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json). It returns four residual streams per input token. It cannot generate text, serve requests or measure full-model throughput.

## Run the check

Use the project root, a Vulkan adapter and a Python environment for preparing and checking the weights. The Rust executable runs independently after preparation.

```sh
python -m pip install numpy==2.0.2 ml_dtypes==0.5.4 tokenizers==0.22.2
python tools/fetch_deepseek_block.py
cargo run --release --locked -- deepseek-block --output artifacts/deepseek41/replay.json
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --isolate
```

The [downloader](../../tools/fetch_deepseek_block.py) requests specific byte ranges from the pinned checkpoint on Hugging Face. It verifies [SHA-256 checksums](../../tools/deepseek41.sha256) before publishing or reusing each slice. The default fixture occupies about 7.39 GB under `artifacts/deepseek41`. It covers the beginning-of-sequence token and `Hello world!` (IDs `0,19923,2058,3`). The router scores all 384 experts. The fixture includes 256 layer-specific routed experts for this sequence. Missing weights cause an error.

- Use a new filename on each run. The CLI refuses to overwrite an existing output. Without `--output` it prints only a JSON summary.
- Choose the same `--layers` value from 1 through 14 for the downloader, executable and reference checker. For a smaller check, three blocks take about 1.65 GB and eight take about 4.25 GB. Use `--dir PATH` consistently for a different directory.
- The block check accepts up to 1,026 token IDs via `--ids`. This diagnostic limit reaches the first 513 completed pairs and keeps the intermediate data bounded. Other sequences may require different experts and Engram rows. The loader also accepts original Safetensors shards 2 through 16 and 47 with a prepared `engram-map.bin` for the 14-block run. Only sliced files have been tested. Leave all source files unchanged during a run.

## Execution

The implementation follows the official [model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py), [quantization kernels](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/kernel.py) and [Engram hashing](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/engram.py). It reads the original weight encoding. [Basalt’s DeepSeek packs](https://github.com/jesdga95/basalt/blob/main/docs/models/deepseek41.md) use a separate format.

| Component | Work performed |
| --- | --- |
| [WGSL kernels](../../src/deepseek/block.wgsl) | Packed FP8 and MXFP4 projections with power-of-two scales, BF16 and FP32 projections, 64-head attention with a 128-token rolling window and a learned sink |
| Routing | Select six of 384 candidates by biased square-root softplus scores. Rust normalizes the six unbiased scores in FP64 before rounding the multipliers to FP32. Add one shared expert |
| [Rust host](../../src/deepseek/math.rs) | RMS normalization, rotary positions, activation rounding, clamped SwiGLU and four-stream mixing with 20 Sinkhorn iterations. Each sublayer passes its input mixing coefficients to the next |
| [Engram](../../src/deepseek/engram.rs) | Hash two-, three- and four-token sequences in block 1. Read 96 rows from the 101 GB table for this replay. Compute four keys and one value in five GPU projections and gate each residual stream |
| [Compressed attention](../../src/deepseek/compression.rs) | Pool each completed token pair with learned channel gates. Rotate the latent at the first position of its pair using YaRN. Pack 512 values into 256 bytes of E2M1 and 32 bytes of E4M3 scales |
| Index selection | Score each available key with 32 query heads using FP4-rounded values. Keep at most 512 entries, sorted by position. The shader reads selected packed rows and the local window in 64-row tiles with one online softmax |
| Expert cache | Size the cache from the adapter memory budget after loading one block. When telemetry is unavailable, allow six experts. Load on demand and evict the least recently used expert first |

This diagnostic reads intermediate results back to the host between GPU passes. The elapsed time covers each block’s token loop, including expert uploads. It excludes initial shader and block setup.

## Sharing and replacing the compressed history

| Source | Read-only consumers | Four-token upload |
| ---: | --- | ---: |
| 2 | 3–7 | 592 bytes |
| 8 | 9–13 | 592 bytes |

Each [source](../../src/deepseek/compression.rs) packs two 288-byte rows and four 32-bit indices for the four-token replay. The [GPU buffer](../../src/deepseek/shared.rs) holds the compressed rows followed by one list of selected row IDs per token. At offset `p` the query can see at most `floor((p+1)/2)` completed pairs. The shader reads only that position’s list even when later rows exist.

Block 8 reuses the allocation after block 7 finishes. It resets visibility to zero and writes its own rows and index lists in queue order. Each consumer checks the source ID and requires a complete history. The compressor, index projections and temporary index keys are released after each source finishes. Queries, the 128-token local window and attention sinks remain specific to each block.

Only blocks 2 and 8 include compressed traces in the JSON. The `shared_attention` reports show 1,184 bytes uploaded across the two sources and zero additional bytes for the ten consumers. These counts exclude weights, activations and local KV traffic.

## Validation on the Radeon RX 9070 XT

The replay uses wgpu over Vulkan, portable FP32 arithmetic and integer unpacking. Only this adapter has been tested for the two groups.

**Does sharing change the result?** The [GPU replay test](../../src/deepseek/mod.rs) rebuilds each consumer’s source in a fresh cache from the same inputs. All ten consumers match exactly on attention, ordered expert IDs, routing weights, next mixing coefficients and output streams. Rebuilding transfers an additional 5,920 bytes of shared state. A single expert slot (`--expert-cache-mib 18`) also reproduces the results from automatic cache sizing.

**Can a token see a future pair?** The four tokens see 0, 1, 1 and 2 compressed rows. The one-token and three-token prefixes reproduce the corresponding outputs in all 14 blocks. [Synthetic GPU tests](../../src/deepseek/compression.rs) check that the same buffer hides old rows at the handoff, read positions in reverse, vary the local window by consumer and check the top 512 out of 513 keys across softmax tiles.

```sh
cargo test --release --locked --lib -- --ignored --test-threads=1 deepseek_window_and_router deepseek_block_replay deepseek_shared_history_keeps_per_token_indices deepseek_sparse_selection_and_tiled_softmax
```

### Independent numerical checks

The [NumPy checker](../../tools/check_deepseek_block.py) requires exact ordered expert IDs and selected positions. It checks a 0.5% relative L2 limit per token for routing weights, attention, the next mixing coefficients and the four output streams together. It also checks each compressed row and visible index score. Like the checkpoint kernel, it multiplies attention scores by a precomputed FP32 inverse square root before softmax.

With `--isolate`, each block receives the preceding GPU output. Each consumer also receives its source’s compressed rows and selections. The checker independently verifies both sources. All 14 blocks pass with wide accumulation, `--fp32` and `--pairwise-fp32`. All 336 ordered expert IDs match in each run. The table shows maximum errors over the four tokens with wide accumulation for the reference projections.

| Block | Compressed attention | Attention error | Stream error | Expert loads / hits |
| ---: | --- | ---: | ---: | ---: |
| 0 | Local only | <0.00001% | 0.00161% | 17 / 7 |
| 1 | Local only | 0.0212% | 0.0512% | 19 / 5 |
| 2 | Source | 0.000067% | 0.00795% | 15 / 9 |
| 3 | Shared | 0.00846% | <0.00001% | 21 / 3 |
| 4 | Shared | 0.000030% | 0.00458% | 18 / 6 |
| 5 | Shared | <0.00001% | 0.00304% | 19 / 5 |
| 6 | Shared | 0.188% | 0.453% | 17 / 7 |
| 7 | Shared | <0.00001% | 0.00788% | 18 / 6 |
| 8 | Source | 0.000128% | 0.000027% | 21 / 3 |
| 9 | Shared | 0.000607% | 0.00291% | 16 / 8 |
| 10 | Shared | <0.00001% | 0.00933% | 19 / 5 |
| 11 | Shared | 0.00218% | 0.102% | 20 / 4 |
| 12 | Shared | <0.00001% | 0.00279% | 18 / 6 |
| 13 | Shared | 0.000041% | 0.000078% | 18 / 6 |

### Where the chained checks diverge

Both commands below **fail** the strict comparison. The first starts from the embedding and uses pairwise FP32 reduction for stream mixing. The second seeds the CPU once with block 7’s GPU output, then computes the new history at block 8 and carries its own outputs forward.

```sh
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --pairwise-fp32 --diagnose
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --from-block 8 --diagnose
```

| First failing block | Observation | Changed FP8 attention inputs at the affected token |
| ---: | --- | ---: |
| 3, second token | Experts 65 and 200 exchange rank | 34 of 5,120 |
| 11, fourth token | 4.38% attention error and 1.09% stream error | 24 of 5,120 |

At both failures, the CPU and GPU compressed values and selected positions match exactly. `--diagnose` recomputes attention with one CPU field at a time, keeping the other inputs from the GPU replay. The FP8 counts compare NumPy reconstructions from those inputs with the isolated reconstruction. On the fourth token at block 11, substituting the CPU residual streams alone changes 23 FP8 inputs. Substituting the mixing coefficients alone changes one. Substituting shared history alone changes none. Starting directly at block 9 with the GPU’s block 8 history reproduces the block 11 failure.

A second probe reruns the preceding CPU experts with the GPU routing weights when their ordered expert IDs match. At block 10, the number of differing stream elements for the fourth token falls from 239 to 28. Two FP8 inputs still differ at block 11 and attention error relative to the GPU remains 4.24%. Routing weights amplify small upstream differences. Matching those weights alone does not restore agreement. These probes run only after a comparison fails and preserve the failure status.

## Remaining work

Block 14 requires the second Engram table and starts the next compressed group. Later blocks add independent index sources, candidate selection and a ratio-one compressor. Final logits, text generation, vision and DSpark remain outside this check. Full-model validation requires an independent upstream run and a separate memory and storage plan.
