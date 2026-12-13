# FP16 KV storage on Radeon

Pass `--kv-cache f16` to the native CLI or native console before loading Qwen4. The default is `f32`. Rust callers can set `LoadOptions::kv_cache` to `KvCache::F16`. Each engine uses one format across all turns and sessions. This keeps recorded command buffers and context reuse consistent. Changing precision requires a new engine.

```powershell
cargo run --release --locked -- console --native --kv-cache f16 --slots auto --port 8744 --start-unloaded
```

These trials use the default [context budget](../../guides/context.md) of 8,192 tokens per chat and sequential scheduling. The console shows KV storage per chat in the native statistics panel and in **Requests**. `GET /api/state` reports `native.kv_cache`, `native.kv_bytes_per_session` and total additional sequence payload `native.extra_session_bytes`. Byte counters return to zero when the model unloads.

## Memory

| Per-session payload | FP32 | FP16 |
| --- | ---: | ---: |
| 10 target attention layers | 320.00 MiB | 160.00 MiB |
| 5 DFlash rings including 8 spare rows | 20.08 MiB | 10.04 MiB |
| Combined keys and values | 340.08 MiB | 170.04 MiB |
| [All sequence state](amd-sessions.md) | 474.76 MiB | 304.72 MiB |

At 8K the two-chat console saves **356,597,760 bytes (340.08 MiB)** with DFlash and 320 MiB without it. These are GPU buffer payloads. Driver allocation granularity and changes in desktop GPU use affect the reported free VRAM. Automatic expert sizing can reuse the savings. The benchmark holds expert capacity fixed.

## Implementation

[Target attention](../../../src/qwen4/kernels/attention.wgsl) packs adjacent channels within each position of a 64-token page. Each writer owns a full 32-bit word. The packed value kernel processes two channels per lane, so it needs two tiles per head. [DFlash](../../../src/qwen4/kernels/draft.wgsl) packs the two channels of each rotary pair together. Both use integer storage and explicit round-to-nearest-even writes, with FP32 arithmetic on read. This storage option needs no shader FP16 arithmetic feature.

[QSA](amd-qsa.md) keeps raw and pooled indexer keys in FP32 at the end of each target buffer. The [Rust layout](../../../src/qwen4/kv.rs) supplies both the allocation size and shader offsets. DeltaNet, convolution history and speculative journals stay in FP32. The setting is independent of projection and expert kernels.

## RX 9070 XT comparison

Measured on Windows with Qwen4-35B-A3B Q2_K and DFlash 2 loaded. Both runs used two resident sessions, 143 average expert slots per layer, a profiled layout, adaptive eviction, 40 GPU routing layers, FP16 projection prefill, matrix prompt experts, short windows, full draft vocabulary and adaptive verification. Each format ran in a separate process. The FP32 run came first. Each warmed up with a prime-list request in both decoding modes, then alternated the order of the modes across three rounds. Each row gives the median of three trials per format.

| Workload | Mode | FP32 KV | FP16 KV |
| --- | --- | ---: | ---: |
| 8,000-token prefill | Greedy | 6.703 s | 5.797 s |
| 8,000-token prefill | DFlash, limit 7 | 6.765 s | 5.872 s |
| 96-token continuation | Greedy | 80.10 tok/s | 80.09 tok/s |
| 96-token continuation | DFlash, limit 7 | 251.45 tok/s | 266.68 tok/s |
| Short prime list, decode | Greedy | 101.53 tok/s | 100.86 tok/s |
| Short prime list, decode | DFlash, limit 7 | 265.93 tok/s | 264.85 tok/s |

FP16 reduced 8,000-token prefill time by 13.5% for greedy and 13.2% for DFlash. The continuation reused 8,003 tokens and processed 31 new prompt tokens before generating 96 tokens of a comma-separated integer sequence. DFlash accepted all 83 proposals in each continuation. This predictable task favored speculative decoding. Greedy long-context decode was effectively unchanged. Short-prompt decode varied by less than 1%. These results are specific to the workloads, hardware and run order. The first greedy continuation was slower in both processes.

### Output checks

- Of 24 matched pairs, 18 produced identical token IDs and EOS status across precision settings. These covered the prime list, retrieval and integer continuation. All 8,000-token prompts returned the expected code `583`.
- The other six pairs were repetitions of one 614-token receiving log with a 96-token output cap. Both formats answered **119 grams**. The explanation diverged at output token 77. All three rounds of each mode produced the same answer for that precision. This small test cannot establish general quality equivalence.
- Greedy and DFlash yielded identical token IDs in all 12 within-format pairs per precision.
- In the [FP16 context test](../../../src/qwen4/bench.rs), greedy and DFlash retrieved the same code from an 8,184-token prompt with eight tokens reserved for output. Reserving nine was rejected. The other chat resumed with 4,098 cached tokens. All 12 [interleaved turns](../../../src/qwen4/session/gpu_tests.rs) matched their single-chat references.
- A separate release console run through the HTTP API retrieved `583` with 8,184 prompt tokens and no cache reuse. The API reported 178,298,880 bytes of KV per chat and 319,524,864 bytes for the additional session. Both counters returned to zero on unload.
- The [round-trip test](../../../src/qwen4/mixer_tests.rs) verified all 131,072 key and value components across two pages against CPU half conversion. Peak absolute attention error against scalar FP32 computation over those rounded values was 1.12 × 10⁻⁸. The original FP32 parity check stayed bit-exact. [Sparse selection and ring tests](../../../src/qwen4/qsa_tests.rs) ran with both cache formats.

## Reproduce

Unload any other full-model processes first. From the project root, use a fresh output directory. The [benchmark](../../../src/qwen4/bench.rs) refuses to overwrite existing results. The summary checks prompt lengths, cache reuse, modes, trial identities and KV byte counts.

```powershell
$results = New-Item -ItemType Directory -Path "artifacts/results/kv-$(Get-Date -Format yyyyMMdd-HHmmss)"
foreach ($mode in 'f32','f16') {
    $env:MOE_KV_CACHE = $mode
    $env:MOE_KV_FILE = Join-Path $results.FullName "kv-$mode.jsonl"
    cargo test --offline --locked --release --lib matched_kv_storage -- --ignored --nocapture --test-threads=1
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed for $mode" }
}
python tools/summarize_kv.py "$results/kv-f32.jsonl" "$results/kv-f16.jsonl"
```

Run the GPU regression tests separately. The final two load both model checkpoints.

```powershell
cargo test --offline --locked --release --lib -- --ignored --nocapture --test-threads=1 packed_kv_roundtrip qsa_tests mixer_parity
cargo test --offline --locked --release --lib long_context_half_kv -- --ignored --nocapture --test-threads=1
cargo test --offline --locked --release --lib alternating_half_kv_sessions -- --ignored --nocapture --test-threads=1
```
