# DeepSeek-V4.1-Flash block checks

[Documentation](../README.md) · [Model coverage](models.md) · [Rust implementation](../../src/deepseek/)

`deepseek-block` runs blocks 0 and 1 of the 40-block [DeepSeek-V4.1-Flash-1017 text backbone](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json). It returns four residual streams per input token. It cannot generate text, serve requests or measure full-model throughput.

## Run the check

Use the project root, a Vulkan adapter and a Python environment for preparing and checking the weights. The Rust executable runs independently after preparation.

```sh
python -m pip install numpy==2.0.2 ml_dtypes==0.5.4 tokenizers==0.22.2
python tools/fetch_deepseek_block.py
cargo run --release --locked -- deepseek-block --output artifacts/deepseek41/replay.json
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json
```

The [downloader](../../tools/fetch_deepseek_block.py) requests specific byte ranges from the pinned checkpoint on Hugging Face. It verifies [SHA-256 checksums](../../tools/deepseek41.sha256) before publishing or reusing each slice. The default fixture occupies about 1.18 GB under `artifacts/deepseek41`. It covers the beginning-of-sequence token and `Hello world!` (IDs `0,19923,2058,3`). The router scores all 384 experts. Only the 17 and 19 distinct routed experts needed by this sequence are downloaded for the two blocks. Missing weights cause an error.

- Use a new filename on each run. The CLI refuses to overwrite an existing output. Without `--output` it prints only a JSON summary.
- Pass `--layers 1` to all three commands after installation to check only block 0 with about 490 MB of weights. Use `--dir PATH` consistently for a different directory.
- The block check accepts up to 129 token IDs via `--ids` to cover a window rollover. Other sequences may require different experts and Engram rows. The loader also accepts original Safetensors shards 2 and 3 for block 0, plus 4 and 47 and a prepared `engram-map.bin` for block 1. Only sliced files have been tested. Leave all source files unchanged during a run.

## Execution

The implementation follows the official [model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py), [quantization kernels](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/kernel.py) and [Engram hashing](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/engram.py). It reads the original weight encoding. [Basalt’s DeepSeek packs](https://github.com/jesdga95/basalt/blob/main/docs/models/deepseek41.md) use a separate format.

| Component | Work performed |
| --- | --- |
| [WGSL kernels](../../src/deepseek/block.wgsl) | Packed FP8 and MXFP4 projections with power-of-two scales, BF16 and FP32 projections, 64-head attention with a 128-token rolling window and a learned sink |
| Routing | Select six of 384 candidates by biased square-root softplus scores. Normalize the original six scores to sum to 1.5. Add one shared expert |
| [Rust host](../../src/deepseek/math.rs) | RMS normalization, rotary positions, activation rounding, clamped SwiGLU and four-stream mixing with 20 Sinkhorn iterations. Each sublayer passes its input mixing coefficients to the next |
| [Engram](../../src/deepseek/engram.rs) | Hash two-, three- and four-token sequences in block 1. Read 96 rows from the 101 GB table for this replay. Compute four keys and one value in five GPU projections and gate each residual stream |
| Expert cache | Size the cache from the adapter memory budget after loading one block. When telemetry is unavailable, allow six experts. Load on demand and evict the least recently used expert first |

This diagnostic reads intermediate results back to the host between GPU passes. The elapsed time covers each block’s token loop, including expert uploads. It excludes initial shader and block setup.

## Validation on the Radeon RX 9070 XT

The [NumPy reference](../../tools/check_deepseek_block.py) checks the ordered IDs exactly and bounds relative L2 error to 0.5% per token for routing weights, attention, the next mixing coefficients and the four output streams together. Its default uses FP64 accumulation for long projections and converts back to FP32 before model rounding. The GPU uses FP32 accumulation.

| Four-token run | Block 0 | Block 1 |
| --- | ---: | ---: |
| Ordered expert IDs matched | 24/24 | 24/24 |
| Maximum stream error, chained reference | 0.0195% | 0.0506% |
| Maximum stream error, isolated FP32 reference | 0.0541% | 0.0088% |
| Automatic cache loads / hits | 17 / 7 | 19 / 5 |
| One-slot cache loads / evictions | 24 / 23 | 24 / 23 |

The one-slot run (`--expert-cache-mib 18`) produced identical routing, attention, mixing coefficients and streams. The following tests exercise cache eviction, attention masking, window replacement and bias handling.

```sh
cargo test --release --locked --lib -- --ignored --test-threads=1 deepseek_window_and_router deepseek_block_replay
python tools/check_deepseek_block.py --output artifacts/deepseek41/replay.json --fp32 --isolate
```

**Open numerical issue.** With `--fp32` alone, NumPy feeds its own FP32 outputs into the next block. On this system the fourth token exceeded tolerance in block 1, with 1.75% attention error and 2.02% stream error. Small rounding differences in the first block’s stream mixing can change later FP8 inputs. The isolated check feeds the GPU’s preceding streams and coefficients to NumPy. It helps locate divergence but cannot establish chained FP32 parity. These tests compare against an independent implementation, without running the full upstream model.

## Remaining work

Block 2 introduces compressed attention. Extending the text path requires that compressor, indexed attention, shared KV state, the remaining backbone including the later Engram layer, final logits and a generation loop. Full-model validation needs a separate memory and storage plan. Vision and DSpark are outside this block check.
