# Native Qwen4 sparse attention at 8K

The Rust wgpu engine defaults to **8,192 tokens per chat**, including the template, history and requested output. The default console runs one request at a time. [Continuous mode](../../guides/continuous.md) shares the configured context across all active slots. At this setting a prompt of 8,184 tokens leaves room to request eight output tokens. A nine-token request on that prompt fails before session selection. The console caps output requests at 4,096 tokens. At 8K each message can contain up to 64 KiB of UTF-8 and the HTTP server accepts up to 128 KiB of JSON. See [configurable context](../../guides/context.md) for other sizes.

## GPU execution

All ten attention layers in the local Q2_K GGUF supply four 128-channel indexer query heads, one 128-channel key projection, a compression ratio of four and a top-k budget of 2,048. The loader checks these parameters and tensor shapes. The [Qwen4 implementation in llama.cpp b13171](https://github.com/ggml-org/llama.cpp/blob/b13171/src/models/qwen4exp.cpp#L800-L864) was the reference for pooling, positions and scoring.

1. The [indexer](../../../src/qwen4/kernels/qsa.wgsl) saves raw projected keys at their absolute positions. The last token of a four-token group averages its four keys, applies RMS normalization and rotates the result at the first position of the group.
2. Each query scores only its completed groups. The score is the sum of four rectified dot products. Ranking drops the shared positive scale factor. Four histogram passes locate the 512th highest score. Ties favor earlier groups. Compacting the winners in chronological order gives each token its own causal selection.
3. [Attention](../../../src/qwen4/kernels/attention.wgsl) reads up to 512 groups and all zero to three tokens in the partial tail. All keys are eligible through token 2,051. At token 2,052 the first 513 complete groups compete for 512 places. The attention softmax and value aggregation use the same selected rows.
4. Short uncached requests skip indexer work. A short cached turn builds keys only so a later continuation can use sparse attention immediately. For longer requests the upfront schedule stays fixed across recorded command buffers. Each row still masks future pools and uncommitted rows are overwritten as decoding advances.

[DFlash 2](../../../src/qwen4/kernels/draft.wgsl) keeps its own 2,048-token sliding window. Its ring has eight additional rows so proposals cannot overwrite the oldest key needed after rejection. Positions for rotary embeddings remain absolute. The target verifies every proposal.

Each [session](amd-sessions.md) uses 474.76 MiB of sequence buffers with DFlash and the default FP32 KV. That includes 320 MiB of target KV and 50 MiB of raw and pooled indexer keys. [FP16 KV storage](amd-kv.md) reduces the total to 304.72 MiB per session. Projection weights, expert residency and scratch remain shared. Use `--slots auto` for automatic expert cache sizing after both sets of state are allocated.

## Radeon validation

The tests ran on Windows with a Radeon RX 9070 XT and the same Qwen4-35B-A3B Q2_K shards for native and llama.cpp b13171 Vulkan. Native settings were 143 average slots per layer, profiled layout, adaptive eviction, 40 GPU routing layers, FP16 prefill, matrix experts, short windows, full draft vocabulary and adaptive verification. The reference used automatic placement, a 1,536 MiB fit target, one slot and an 8,192-token context. The servers ran separately with reasoning off and greedy target sampling.

### Retrieval and prefill time

The test placed code `583` at the start, inserted exactly 4,050 or 8,139 repetitions of ` test`, then asked for the code. Both engines counted the same number of prompt tokens and returned `583`. Native greedy and DFlash produced the same three visible IDs `[20, 23, 18]` followed by EOS at the long boundary.

| Prompt tokens | Native greedy | Native DFlash, up to 7 | llama.cpp Vulkan |
| ---: | ---: | ---: | ---: |
| 4,095 | — | 3.28 s | 2.58 s |
| 8,184 | 6.81 s | 6.91 s | 4.25 s |

These are individual engine-reported prefill timings with zero reused prompt tokens. The dash indicates an unmeasured case. The physical expert cache can remain warm across turns. This short-answer test measures retrieval and gives an indication of prompt cost. It cannot establish sustained decode speed, general long-context accuracy or concurrent throughput.

### Receiving log over HTTP

A separate release-server check sent 365 distinct rows to each engine with a 6,982-token total and prompt reuse disabled. Both returned `583` for bin 017. Native prefill took 8.09 s for greedy and 6.26 s for DFlash. llama.cpp reported 4.75 s. A single run per mode cannot separate cache warmup from steady-state performance. The 8,184-token code prompt also passed through the native API.

The following Python snippet reproduces the log text. Send it as the sole user message with temperature zero, reasoning disabled, eight output tokens and no prompt reuse.

```python
rows = []
for i in range(1, 366):
    mass = 583 if i == 17 else 100 + (137 * i + 61) % 899
    rows.append(f"Bin {i:03d} received {mass} grams of quartz on day {1+i%7}.")
prompt = ("Read the following receiving log.\n" + "\n".join(rows)
          + "\nHow many grams did bin 017 receive? Reply with just the number.")
```

### Regression coverage

- [CPU reference and GPU fixtures](../../../src/qwen4/qsa_tests.rs) cover 11 inputs from 2,048 through 8,192 positions. They check normalized rotary scores, exact rank and tie handling against a CPU sort of GPU logits, and weighted attention against a CPU sum. Raw keys span 127-token chunks. A separate test checks all eight DFlash queries around ring wraps and at the context limit.
- [Full model retrieval](../../../src/qwen4/bench.rs) crossed the selection threshold with 2,043 cached tokens and 21 new ones. After a different chat ran near capacity, the shorter chat reused 4,098 tokens and processed 21 new ones. Both follow-ups returned `583`.
- [Session tests](../../../src/qwen4/session/gpu_tests.rs) repeated the 12 interleaved turns and compared idle-state fingerprints with the larger buffers. The reduced draft head also matched full projection for up to 31,395 candidate rows across seven positions.

Run these checks from the project root with the model unloaded in other processes. The last two commands load both checkpoints and use the Radeon configuration above.

```powershell
cargo test --release --offline --locked --lib qsa_tests -- --ignored --nocapture --test-threads=1
cargo test --release --offline --locked --lib mixer_parity -- --ignored --nocapture --test-threads=1
cargo test --release --offline --locked --lib reduced_draft_head_matches_full_projection -- --ignored --nocapture --test-threads=1
cargo test --release --offline --locked --lib long_context_retrieval -- --ignored --nocapture --test-threads=1
cargo test --release --offline --locked --lib alternating_chat_sessions -- --ignored --nocapture --test-threads=1
```
