# DeepSeek-V4.1-Flash block checks

[Documentation](../README.md) · [Model coverage](models.md) · [Rust implementation](../../src/deepseek/)

`deepseek-block` runs blocks 0 through 7 of the 40-block [DeepSeek-V4.1-Flash-1017 text backbone](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json). It returns four residual streams per input token. It cannot generate text, serve requests or measure full-model throughput.

## Run the check

Use the project root, a Vulkan adapter and a Python environment for preparing and checking the weights. The Rust executable runs independently after preparation.

```sh
python -m pip install numpy==2.0.2 ml_dtypes==0.5.4 tokenizers==0.22.2
python tools/fetch_deepseek_block.py
cargo run --release --locked -- deepseek-block --output artifacts/deepseek41/replay.json
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --isolate
```

The [downloader](../../tools/fetch_deepseek_block.py) requests specific byte ranges from the pinned checkpoint on Hugging Face. It verifies [SHA-256 checksums](../../tools/deepseek41.sha256) before publishing or reusing each slice. The default fixture occupies about 4.25 GB under `artifacts/deepseek41`. It covers the beginning-of-sequence token and `Hello world!` (IDs `0,19923,2058,3`). The router scores all 384 experts. The fixture includes 144 layer-specific routed experts for this sequence. Missing weights cause an error.

- Use a new filename on each run. The CLI refuses to overwrite an existing output. Without `--output` it prints only a JSON summary.
- Choose the same `--layers` value from 1 through 8 for the downloader, executable and reference checker. A three-block replay takes about 1.65 GB. Use `--dir PATH` consistently for a different directory.
- The block check accepts up to 1,026 token IDs via `--ids`. This diagnostic limit reaches the first 513 completed pairs and keeps the intermediate data bounded. Other sequences may require different experts and Engram rows. The loader also accepts original Safetensors shards 2 through 10 and 47 with a prepared `engram-map.bin` for the eight-block run. Only sliced files have been tested. Leave all source files unchanged during a run.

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

## How blocks 3–7 share attention

[Block 2](../../src/deepseek/compression.rs) builds one [GPU buffer](../../src/deepseek/shared.rs) per replay with all compressed rows followed by a compact list of selected row IDs for each token. At offset `p` the query can see at most `floor((p+1)/2)` completed pairs. The shader reads only that position’s list even when later rows already exist. The compressor, index projections and temporary index keys are released after block 2.

Each consumer has read-only access to that buffer. Its query, local 128-token window and attention sinks come from its own weights. The sinks sit after the local ring, so the shader uses the same number of storage bindings as before. It reads four adjacent values per FP4 lookup and accumulates 16 partial dot products before reducing them in pairs.

In the four-token replay, block 2 uploads two 288-byte rows and four 32-bit indices, **592 bytes total**. Each of blocks 3–7 uploads zero bytes for that state. The `shared_attention` report shows these writes separately from model weights, activations and local KV traffic. The JSON contains the full compressed trace only once, under block 2.

## Validation on the Radeon RX 9070 XT

The four-token replay uses real checkpoint slices on wgpu over Vulkan. The shader uses portable FP32 arithmetic and integer unpacking. Only this adapter has been tested for the shared group.

**Does sharing change the result?** The [GPU replay test](../../src/deepseek/mod.rs) rebuilds block 2 from the same block 1 streams in a fresh cache before each consumer. It then runs that consumer with the same input as in the shared run. All five consumers match exactly on attention, ordered expert IDs, routing weights, next mixing coefficients and output streams. Rebuilding transfers an additional 592 bytes per consumer, or 2,960 bytes total. This measures shared-state traffic only.

**Can a token see a future pair?** The four tokens see 0, 1, 1 and 2 compressed rows. The one-token and three-token prefixes reproduce the corresponding outputs in all eight blocks. [Synthetic GPU tests](../../src/deepseek/compression.rs) read positions in reverse after the source finishes, vary the local window by consumer and check the top 512 out of 513 keys across softmax tiles. The real replay also gives identical results with a single expert slot (`--expert-cache-mib 18`) and automatic cache sizing.

```sh
cargo test --release --locked --lib -- --ignored --test-threads=1 deepseek_window_and_router deepseek_block_replay deepseek_shared_history_keeps_per_token_indices deepseek_sparse_selection_and_tiled_softmax
```

### Independent numerical checks

The [NumPy checker](../../tools/check_deepseek_block.py) requires exact ordered expert IDs and selected positions. It checks a 0.5% relative L2 limit per token for routing weights, attention, the next mixing coefficients and the four output streams together. It also checks each compressed row and visible index score. Like the checkpoint kernel, it multiplies attention scores by a precomputed FP32 inverse square root before softmax.

With `--isolate`, each block receives the preceding GPU output. Blocks 3–7 also receive block 2’s compressed rows and selections, which the checker independently verifies at the source. All eight blocks pass with wide accumulation, `--fp32` and `--pairwise-fp32`. All 192 ordered expert IDs match in each run. The table shows maximum errors over the four tokens with wide accumulation for the reference projections.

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

### Limits of the chained comparison

The chained checks below **fail** on the same replay. The first starts from the embedding and uses pairwise FP32 reduction for stream mixing. Blocks 0–2 pass, then experts 65 and 200 exchange rank at the second token of block 3. The second check seeds the CPU reference once with block 2’s GPU outputs and carries the CPU streams through the consumers. Blocks 3–5 pass, then block 6 reaches 4.04% attention error and 1.54% stream error.

```sh
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --pairwise-fp32
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --from-block 3
```

These checks measure accumulated differences across blocks. Small changes near a BF16 rounding midpoint can change a later FP8 input. Use `--compare-references --pairwise-fp32` or `--compare-references --fp32` without `--output` to measure the disagreement between CPU accumulation methods alone. Exact agreement with a rebuilt GPU cache establishes reuse correctness for this replay. End-to-end numerical agreement remains open.

## Remaining work

Block 8 starts the next group and must replace the shared rows and selections with its own. Later blocks require additional KV and index sources, a second Engram table, candidate selection and a ratio-one compressor. Final logits, text generation, vision and DSpark remain outside this check. A full-model comparison requires an independent upstream run and a separate memory and storage plan.
