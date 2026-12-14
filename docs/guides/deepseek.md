# DeepSeek-V4.1-Flash block checks

[Documentation](../README.md) · [Model coverage](models.md) · [Rust implementation](../../src/deepseek/)

`deepseek-block` runs blocks 0, 1 and 2 of the 40-block [DeepSeek-V4.1-Flash-1017 text backbone](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json). It returns four residual streams per input token. It cannot generate text, serve requests or measure full-model throughput.

## Run the check

Use the project root, a Vulkan adapter and a Python environment for preparing and checking the weights. The Rust executable runs independently after preparation.

```sh
python -m pip install numpy==2.0.2 ml_dtypes==0.5.4 tokenizers==0.22.2
python tools/fetch_deepseek_block.py
cargo run --release --locked -- deepseek-block --output artifacts/deepseek41/replay.json
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --pairwise-fp32
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --isolate
```

The [downloader](../../tools/fetch_deepseek_block.py) requests specific byte ranges from the pinned checkpoint on Hugging Face. It verifies [SHA-256 checksums](../../tools/deepseek41.sha256) before publishing or reusing each slice. The default fixture occupies about 1.65 GB under `artifacts/deepseek41`. It covers the beginning-of-sequence token and `Hello world!` (IDs `0,19923,2058,3`). The router scores all 384 experts. The fixture includes only the distinct experts needed by that sequence, with 17 in block 0, 19 in block 1 and 15 in block 2. Missing weights cause an error.

- Use a new filename on each run. The CLI refuses to overwrite an existing output. Without `--output` it prints only a JSON summary.
- Pass `--layers 1` or `--layers 2` to the downloader, executable and reference checker for a smaller replay of about 490 MB or 1.18 GB. Use `--dir PATH` consistently for a different directory.
- The block check accepts up to 1,026 token IDs via `--ids`. This diagnostic limit reaches the first 513 completed pairs and keeps the intermediate data bounded. Other sequences may require different experts and Engram rows. The loader also accepts original Safetensors shards 2 and 3 for block 0, plus 4 and 47 and a prepared `engram-map.bin` for block 1 and shard 5 for block 2. Only sliced files have been tested. Leave all source files unchanged during a run.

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

## Validation on the Radeon RX 9070 XT

The [NumPy checker](../../tools/check_deepseek_block.py) requires exact ordered expert IDs and compressed positions. It checks a 0.5% relative L2 limit per token for routing weights, attention, the next mixing coefficients and the four output streams together. It also checks each compressed row and visible index score. The shader accumulates in FP32. Rust uses wider accumulation for the Engram gate and the final six routing multipliers.

| Four-token replay | Block 0 | Block 1 | Block 2 |
| --- | ---: | ---: | ---: |
| Ordered expert IDs matched | 24/24 | 24/24 | 24/24 |
| Maximum stream error, chained pairwise FP32 | 0.00095% | 0.00396% | 0.00938% |
| Maximum stream error, isolated FP32 BLAS | 0.0541% | 0.00879% | 0.0000254% |
| Maximum stream error, isolated wide accumulation | 0.00161% | 0.0512% | 0.00795% |
| Automatic cache loads / hits | 17 / 7 | 19 / 5 | 15 / 9 |
| One-slot cache loads / evictions | 24 / 23 | 24 / 23 | 24 / 23 |

The chained `--pairwise-fp32` run sums each 20,480-term hyper-connection projection along a contiguous axis. NumPy uses pairwise FP32 reduction there. Each block consumes the preceding reference output. The isolated runs instead use the preceding GPU output so each block starts from identical data. These are independent calculations on checkpoint slices. They do not establish equivalence to upstream text generation.

Only completed pairs are visible in block 2. The four tokens see zero, one, one and two compressed entries respectively. Removing the fourth token left the first three outputs unchanged. Limiting the cache to one expert with `--expert-cache-mib 18` reproduced all intermediate and final values. A separate synthetic Vulkan test supplies 513 keys, checks the top 512 and verifies that a larger score in a later tile rescales the previous softmax terms.

```sh
cargo test --release --locked --lib -- --ignored --test-threads=1 deepseek_window_and_router deepseek_block_replay deepseek_sparse_selection_and_tiled_softmax
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --fp32 --isolate
```

### Sensitivity to accumulation order

Two chained checks still exceed tolerance on the fourth token. The original `--fp32` uses the host BLAS reduction for stream mixing and reaches 2.02% stream error in block 1. The default reference accumulates long projections in FP64 and reaches 1.47% stream error, 2.08% attention error and 2.21% index score error in block 2. A small rounding difference near a BF16 midpoint can change a later FP8 input and affect many output values. Both modes retain the same error threshold.

The CPU-only comparison computes the smallest possible worst-case relative error against two reference vectors, `norm(a - b) / (norm(a) + norm(b))`. This bound reached 1.008% for BLAS FP32 versus wide accumulation in block 1 and 0.732% for pairwise FP32 versus wide accumulation in block 2. A single output cannot meet both 0.5% limits at those positions. The commands below intentionally return a failure when the limits do not overlap.

```sh
python tools/check_deepseek_block.py --compare-references --fp32
python tools/check_deepseek_block.py --compare-references --pairwise-fp32
```

## Remaining work

The next step is sharing block 2’s compressed cache and indices with its consumers. Later blocks require additional KV and index sources, a second Engram table, candidate selection and a ratio-one compressor. Final logits, text generation, vision and DSpark remain outside this check. A full-model comparison requires an independent upstream run and a separate memory and storage plan.
