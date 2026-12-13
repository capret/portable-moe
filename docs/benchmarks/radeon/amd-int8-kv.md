# INT8 target KV for native Qwen4

Choose **Load model → KV cache precision → INT8** to fit more context into a given page budget. Unload first to change formats. An unload clears GPU prefixes. FP32 remains the CLI default. FP16 remains a good choice when reproducing the earlier [Radeon tests](amd-kv.md) or comparing outputs against an existing FP16 run.

```powershell
cargo run --release --locked -- console --native --max-running auto --context auto --kv-cache int8 --start-unloaded
```

The native CLI accepts the same `--kv-cache` option. Rust callers can select `KvCache::Int8`. The console accepts `{"load":true,"kv_cache":"int8","context":"auto","max_running":"auto"}` at `POST /api/model`. Older consoles without `native.kv_bytes_per_token` hide the selector. The model uses its original Q2_K shards. This changes activation storage only.

## What fits in memory

| Allocation across ten attention layers | FP16 | INT8 |
| --- | ---: | ---: |
| Target K and V per token, including scales | 20 KiB | 10.625 KiB |
| Sparse index per token | 6.25 KiB | 6.25 KiB |
| One 64-token page, including index | 1,720,320 B | 1,105,920 B |
| Full 8,192-token pool, including index | 210 MiB | 135 MiB |
| Full 32,768-token pool, including index | 840 MiB | 540 MiB |
| Full 65,536-token pool, including index | 1,680 MiB | 1,080 MiB |

The 46.875% reduction in target KV becomes **35.71% less memory per page** once the FP32 sparse index is included. Larger rows in the table are storage calculations. Actual [context sizing](../../guides/context.md) also depends on the binding limit, workspace, memory budget, model and private state.

- **Slots → Shared context** reports the live allocation, including free pages still backed by the arena. Savings compare the same number of backed pages in FP16. This figure excludes model weights, allocator overhead and private state.
- `native.pool.bytes_per_page`, `backed_pages` and `backed_bytes` track that allocation. With continuous batching, all active chats share the pool. Sequential mode allocates a separate full context per chat.
- `native.kv_bytes_per_session` counts the full target KV plus one optional DFlash ring set, excluding the index. At 8,192 tokens with DFlash, the measured values were 178,298,880 bytes for FP16 and 99,655,680 bytes for INT8. In a continuous request's own report, the target portion counts mapped pages for that request. Each private DFlash ring set stays at 10.04 MiB in both modes. Recurrent state and rollback buffers are unchanged.

## Storage and execution

The [writer](../../../src/qwen4/kernels/attention.wgsl) quantizes keys after normalization and rotary embedding. Each token has two 256-channel key heads and two value heads. Every 64 channels have an independent FP32 scale equal to the largest absolute value divided by 127. Zero groups store a zero scale and zero bytes. Four signed values share a 32-bit word. The [layout](../../../src/qwen4/kv.rs) counts 1,024 data bytes and 64 scale bytes per token per layer. Keys and their scale planes are channel-major. Values and their scales are row-major. Scales travel with pages during pool growth, reuse and speculative overwrites.

The score kernel applies each key scale once per 64-channel partial dot product. Value attention computes the softmax denominator before multiplying weights by their value scales. Four sets of 16 lanes accumulate disjoint positions, then combine in FP32. The shader uses standard WGSL integer packing, FP32 and workgroup barriers. It needs neither native FP16 arithmetic nor a particular subgroup width. The [DFlash writer](../../../src/qwen4/kernels/draft.wgsl) keeps its separate paired FP16 layout.

## RX 9070 XT measurements

### Isolated attention

The [GPU timestamp test](../../../src/qwen4/mixer_tests.rs) alternated formats on identical inputs. It ran four warm-up rounds and reports the median of 16 timed rounds. Each sample averaged 32 passes for one or eight rows, four passes for 128 rows. Times cover one layer's key rotation, KV writes, scores and values. They exclude projections, sparse selection, routing, experts and draft computation.

| Query rows | Visible positions at last row | FP16 | INT8 |
| ---: | ---: | ---: | ---: |
| 1 | 128 | 19.468 µs | 13.137 µs |
| 1 | 2,048 | 123.496 µs | 51.985 µs |
| 8 | 2,048 | 151.294 µs | 126.425 µs |
| 128 | 2,048 | 1,582.425 µs | 1,698.695 µs |

INT8 took 58% less time at one row and 2,048 positions, 16% less at eight rows and 7% more at 128 rows. The initial implementation summed every position serially in each lane and took 432 µs at one row and 2,048 positions. Splitting the sums across lanes and issuing four independent reads together removed that bottleneck.

### Full model

Windows, wgpu/Vulkan, Qwen4-35B-A3B Q2_K, DFlash 2, two resident sessions, 8,192 tokens each, 120 average expert slots per layer, profiled placement, adaptive eviction, 40 GPU routing layers, FP16 projection prefill, matrix prompt experts, short windows, full draft vocabulary and adaptive verification. The [benchmark](../../../src/qwen4/bench.rs) warmed up both decode modes and alternated greedy and seven-token drafting across three rounds per precision. The three measured runs used separate processes in the order INT8, FP16, INT8. The second INT8 run checked reproducibility. Between INT8 runs the benchmark added a field recording total expert slots. The shader and runtime settings stayed the same.

| Median of three trials per run | INT8 first | FP16 | INT8 repeat |
| --- | ---: | ---: | ---: |
| 8,000-token prefill, greedy | 12.484 s | 6.434 s | 6.346 s |
| 8,000-token prefill, DFlash | 12.444 s | 6.564 s | 6.447 s |
| 96-token continuation, greedy | 43.03 tok/s | 71.49 tok/s | 78.03 tok/s |
| 96-token continuation, DFlash | 267.97 tok/s | 235.25 tok/s | 237.02 tok/s |
| Short prime list, greedy | 101.28 tok/s | 89.40 tok/s | 90.03 tok/s |
| Short prime list, DFlash | 281.81 tok/s | 235.77 tok/s | 252.17 tok/s |

[All 72 trials](../data/amd-int8-kv-trials.csv) include the cache bytes, generated length, acceptance and exact output match against the corresponding FP16 trial. The first INT8 run took nearly twice as long for prefill as the repeat. Other software used the GPU during the broader test session. Its contribution to individual runs is unknown. These runs show a reliable memory reduction and workload-dependent speed. They do not establish a general end-to-end speedup.

Each INT8 run matched FP16 token IDs and EOS in 18 of 24 cases. All 18 retrievals across the three runs returned `583`. Every continuation reused 8,003 cached tokens. DFlash accepted all 83 proposals on each continuation. All 18 log answers included the expected 119 grams. Their explanations differed, including between the two INT8 runs, which matched each other in 19 of 24 cases. The first INT8 run matched greedy and DFlash in 11 of 12 pairs. The other two runs matched in all 12. The one difference began at the first token of the log answer. The tests cover a small set of repeated prompts and do not establish quality equivalence.

### Checks

- The two-page round trip checked 131,072 INT8 key and value components against FP32 inputs, including zero groups and both heads. Every scaled error was within 0.5001 quantization steps. Peak absolute attention error was 1.12 × 10⁻⁸ against a scalar reference using the dequantized cache. This measures reader correctness separately from quantization loss.
- [Sparse attention tests](../../../src/qwen4/qsa_tests.rs) passed around the 2,052-token selection boundary and at 33,011 positions. The private DFlash rings passed wraparound tests. The 33,011-position check uses synthetic state.
- The [standard kernel test](../../../src/qwen4/generate/continuous/gpu_tests.rs) used a 3,073-token budget and two prompts of 2,108 and 35 tokens. Both 16-token outputs matched isolated INT8 generation over 14 shared steps. The pool released all backing after both requests finished. This path uses standard projections without cooperative matrices or native FP16 arithmetic.
- A release console started in FP16 and loaded INT8 via HTTP. Eight active and two queued requests exercised DFlash batching, paired scoring, adaptive row selection, cancellation and slot reuse. A queued arithmetic request took the cancelled slot and returned `42` while the other seven continued. At 16 backed pages, the API reported 17,694,720 bytes (16.875 MiB), a saving of 9.375 MiB versus 16 FP16 pages. The backing returned to zero after all requests drained. Unload cleared the active pool and session byte counter.

## Reproduce

Run from the project root with other model processes unloaded. The first command uses synthetic data. The second uses the local Q2_K model with standard kernels. The timing loop also requires DFlash 2 and matrix support. Adjust the expert slot count for the adapter and keep it identical across both formats.

```powershell
cargo test --offline --locked --release --lib -- --ignored --nocapture --test-threads=1 compare_kv_attention packed_kv_roundtrip qsa_tests mixer_parity
cargo test --offline --locked --release --lib continuous_portable_int8 -- --ignored --nocapture --test-threads=1

$results = New-Item -ItemType Directory -Path "artifacts/results/kv-$(Get-Date -Format yyyyMMdd-HHmmss)"
$env:MOE_SLOTS = "120"
foreach ($mode in 'int8','f16') {
    $env:MOE_KV_CACHE = $mode
    $env:MOE_KV_FILE = Join-Path $results.FullName "kv-$mode.jsonl"
    cargo test --offline --locked --release --lib matched_kv_storage -- --ignored --nocapture --test-threads=1
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed for $mode" }
}
python tools/summarize_kv.py --int8 "$results/kv-f16.jsonl" "$results/kv-int8.jsonl"
```
