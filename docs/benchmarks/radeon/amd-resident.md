# Qwen4 on the RX 9070 XT · transfer overlap and resident experts

**Use 120 average expert slots on this machine as a starting point.** On the 614-token log, all three 4,800-slot configurations decoded at 82.1–82.5 tokens/s with greedy sampling and 103.7–104.3 with DFlash 2. The larger pool sometimes reached 106 tokens/s and sometimes fell below 40. Keeping three layers resident at 4,800 slots saved 936 MiB of host expert buffers with almost unchanged latency. The paired test measured a **1.8% warm prefill gain** from transfer overlap. DFlash delivered the substantial decode gain.

[All 200 measured server requests](../data/amd-resident.csv) · [24 paired kernel trials](../data/amd-resident-paired.csv) · [Runner](../../../tools/bench_windows.ps1) · [Validation](../../../tools/summarize_resident.py)

## Three engines and the 4,800-slot native pool

Rates are median tokens/s. Parentheses give the minimum and maximum log decode rate. Times are median engine seconds. Each row has five measurements per prompt. The native pool is 5.71 GiB. Strata used automatic cache sizing and llama.cpp used automatic fitting. The native configurations below were measured after investigating the larger pool.

| Engine or layout | Draft | Log prefill | Log decode (range) | Log s | Primes prefill | Primes decode | Primes s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| llama.cpp Vulkan | Off | 756.58 | 43.56 (43.37–44.08) | 3.981 | 148.10 | 43.99 | 0.841 |
| Strata HIP | Off | 1,310.60 | 80.80 (78.10–81.80) | 2.019 | 158.60 | 70.90 | 0.613 |
| Profiled, separate | Off | 1,164.84 | 82.11 (81.65–82.40) | 1.881 | 374.26 | 90.93 | 0.384 |
| Profiled, separate | DFlash 2 | 1,143.05 | 104.28 (103.71–104.35) | 1.601 | 393.30 | 256.17 | 0.197 |
| Profiled, overlap | Off | 1,181.32 | 82.22 (82.09–82.73) | 1.869 | 385.89 | 91.04 | 0.380 |
| Profiled, overlap | DFlash 2 | 1,163.61 | 103.73 (103.20–103.87) | 1.597 | 395.65 | 254.63 | 0.196 |
| Resident, overlap | Off | 1,178.25 | 82.46 (82.08–82.92) | 1.867 | 370.25 | 90.50 | 0.387 |
| Resident, overlap | DFlash 2 | 1,153.65 | 103.73 (103.26–104.16) | 1.602 | 388.07 | 254.07 | 0.198 |

On the log, Strata processed the prompt fastest. Greedy native inference with resident storage decoded 2.1% faster than Strata. The difference is small relative to the variation between launches. With DFlash, the same native configuration decoded 28.4% faster than Strata and 2.38 times as fast as llama.cpp. Only native runs used DFlash. The short primes prompt is particularly easy to predict and skips the mixed transfer path.

All 200 timed requests passed the answer and cache checks. The [validator](../../../tools/summarize_resident.py) compared the complete token lists of all 180 native requests across both pool sizes and both draft modes. There was one native sequence per prompt. The CSV includes their SHA-256 hashes. The raw trial files and server logs are stored locally under `artifacts/results/amd-overlap-v2`, `amd-overlap-repeat` and `amd-overlap-120`.

## Why the larger pool needs caution

The first four native launches used 5,720 slots. The next two repeated both profiled modes in fresh processes with greedy and DFlash order reversed. These runs used the same executable and the same launch options apart from transfer and layout selection. All rows are included.

| Engine or layout | Draft | Log prefill | Log decode (range) | Log s | Primes prefill | Primes decode | Primes s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Profiled, separate | Off | 630.52 | 30.70 (29.17–31.36) | 4.606 | 203.48 | 32.41 | 0.966 |
| Profiled, separate | DFlash 2 | 598.61 | 36.65 (34.36–38.43) | 4.054 | 202.54 | 85.62 | 0.487 |
| Profiled, overlap | Off | 1,233.53 | 83.56 (83.32–83.91) | 1.828 | 401.46 | 91.11 | 0.379 |
| Profiled, overlap | DFlash 2 | 1,213.26 | 105.92 (104.76–106.59) | 1.554 | 409.94 | 288.32 | 0.182 |
| Resident, overlap | Off | 1,224.65 | 83.63 (83.30–84.19) | 1.829 | 373.56 | 91.34 | 0.383 |
| Resident, overlap | DFlash 2 | 1,205.05 | 106.11 (105.95–106.42) | 1.557 | 397.21 | 254.27 | 0.196 |
| Resident, separate | Off | 654.20 | 31.53 (29.53–31.77) | 4.462 | 209.52 | 33.74 | 0.976 |
| Resident, separate | DFlash 2 | 637.80 | 37.10 (36.54–38.99) | 3.943 | 201.47 | 93.78 | 0.457 |
| Profiled, separate (repeat) | Off | 648.45 | 31.11 (30.53–31.97) | 4.512 | 211.27 | 33.83 | 0.935 |
| Profiled, separate (repeat) | DFlash 2 | 631.96 | 38.78 (38.32–39.73) | 3.820 | 196.11 | 103.15 | 0.441 |
| Profiled, overlap (repeat) | Off | 567.79 | 27.01 (26.25–27.91) | 5.190 | 32.74 | 102.50 | 1.384 |
| Profiled, overlap (repeat) | DFlash 2 | 583.44 | 32.48 (30.34–33.06) | 4.431 | 180.28 | 85.27 | 0.507 |

The same profiled overlap configuration fell from 105.92 to 32.48 DFlash tokens/s on the log with identical tokens and median miss counts. The separate control also had slow launches. Even the primes prompt showed substantial variation without any mixed fills. Reported post-load headroom was around 0.7–0.8 GiB at 5,720 slots and 1.8 GiB at 4,800. Memory pressure is plausible. These measurements cannot establish the cause. We ran one fresh process per smaller configuration. More independent launches would help quantify variability. Use the within-process test below to estimate the effect of overlap.

## Transfer verification

The [earlier experiment](amd-expert-pipeline.md) combined cooperative matrix work with copies into the same weight buffer. Some replays changed prompt routing before the first output token. Moving those jobs to a different workgroup grid also failed a later replay. We could not establish the precise driver or shader cause.

The [replacement](../../../src/qwen4/kernels/expert_overlap.wgsl) keeps cooperative matrix work read-only on expert weights. After Q2_K gate and up weights arrive, one GPU dispatch can run scalar gate/up jobs and copy Q4_K down weights to a disjoint region. Matrix-only waves use the regular fill. The down projection follows the copy. The counter records eligible fills scheduled this way. It cannot measure how much time the GPU executed both kinds of work simultaneously.

* The [kernel test](../../../src/qwen4/prompt.rs) compared expert bytes and activations with the separate path across misses, hits and slot reuse.
* Four runs of [interleaved_log_routing](../../../src/qwen4/generate/continuous/gpu_tests/elastic.rs) completed 64 log generations at 128 average slots. Each process compared the first prompt chunk’s per-layer expert IDs and every generated token across 8 overlap, 4 separate GPU and 4 CPU-planned generations. The tests also exercise cache growth, reclamation and cancellation before replay.
* Eight more generations in `resident_overlap` compared the two layouts with transfers on and off, checked the same routes and outputs and verified zero misses and no host backing for the four permanent banks. The combined count is 36 overlap requests and 36 controls. These checks cover one adapter and one long prompt. A rare failure elsewhere remains possible.

### Paired measurement

The [paired trial file](../data/amd-resident-paired.csv) isolates the scheduling change within one model load. It uses a separate Rust harness with 4,800 profiled slots, 8,192 context, FP32 KV, full-vocabulary DFlash 2 with up to seven proposals, adaptive verification and short windows disabled. This harness generated 112 tokens. The server comparison above used a different KV configuration. Each variant ran first in two of the four timed rounds. Cold resets logical expert residency while weights remain loaded. Warm repeats the complete prompt without prefix reuse.

| Expert cache | Separate prefill tok/s | Overlap prefill tok/s | Change | Separate decode tok/s | Overlap decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 948.53 | 967.30 | +2.0% | 78.73 | 79.66 |
| Warm | 1,123.73 | 1,143.48 | +1.8% | 79.11 | 78.62 |

All 24 generations matched on output IDs, including four warm-ups and four profiling passes. The paired checks also verified equal matrix work and fill counts. Overlap scheduled 2,999 of 3,036 warm prompt fills in the mixed dispatch. Median warm prefill fell by 9.4 ms. The decode rate moved less than 1% on the warm prompt.

## Expert storage

The [resident layout](../../../src/qwen4/layout.rs) redistributes a fixed slot budget. At 143 average slots it keeps all 256 experts of layers 0, 2, 14 and 39 in their GPU slots. The choice uses the existing Qwen4 profile. Each of these GPU-routed layers can skip a 312 MiB host bank. Fixed sizing skips the allocation upfront. Automatic sizing releases redundant banks once placement is known. This reduces steady-state storage and can still require more memory during loading. The [loader](../../../src/qwen4/routing.rs) stages eight experts at a time, keeping Q2_K and Q4_K bytes unchanged. The original GGUF files stay in place.

| Layout at 5,720 slots | GPU expert pool | Host expert banks | Log prompt fills, greedy / DFlash | Log decode misses, greedy / DFlash |
| --- | ---: | ---: | ---: | ---: |
| Profiled | 6.81 GiB | 12.19 GiB | 2,089 / 2,194 | 1,715 / 2,037 |
| Resident | 6.81 GiB | 10.97 GiB | 2,281 / 2,348 | 1,762 / 2,075 |

Host bank allocations fell by **1,248 MiB (10%)**. These numbers measure expert buffers only. Process memory, the OS file cache and total VRAM include other allocations. The remaining layers received fewer slots and needed more fills. The memory saving is the reason to use this option. The two layouts had nearly identical median log latency with overlap and DFlash in the first server comparison.

At the smaller 4,800-slot budget the resident layout pinned three layers. Host expert storage fell from 12.19 GiB to 11.27 GiB. With overlap and DFlash the profiled and resident layouts needed 3,027 and 3,134 prompt fills, followed by 2,877 and 2,944 decode misses respectively. The extra misses bought a 936 MiB host saving.

### Concurrent console check

A separate HTTP smoke test loaded the resident layout and overlap through the console API with 104 average slots, two resident layers, 8,192 context, FP16 KV, elastic experts and batched drafts. Eight counting requests each generated 80 tokens and started at the expected number. The scheduler reached 32 rows and lent up to 80 slots to experts. No backed KV pages remained after the requests, and unloading succeeded. This check exercised scheduling and cleanup. Its timings are excluded from the single-request results.

## Server setup

13 December 2026, Windows, Radeon RX 9070 XT 16 GB, driver 32.0.31044.16, Ryzen 5 9600X. One local engine at a time, one active request, 2,048 context, same source Qwen4-35B-A3B Q2_K shards, temperature zero, thinking disabled. The client checks zero cached prompt tokens. Expert weights can stay warm. Each prompt and mode has one unmeasured warm-up followed by five timed requests. Medians are computed per metric. Engine seconds are the median of the prompt and decode times added for each request. They exclude model loading, HTTP and client polling.

* llama.cpp b13171 used Vulkan0, automatic fitting with a 1,024 MiB target reserve and one slot. Startup reported CPU tensor placement and disabled two unsupported fused operations.
* Strata HIP 0.1.76 used GPU 0 with FP16 KV and no draft. It enabled CPU sharing for prompt experts and chose 6,136 expert slots (7.30 GiB) after reducing the initial placement. It fell back to file-backed experts when its full arena and RAM reserve would not fit. Its [local repack](amd-strata.md#checkpoint-fidelity) rounds some tensors and quantizes hyperconnection projections to Q8_0 at load.
* Portable-moe used Rust wgpu/Vulkan, adapter 0, FP16 KV, adaptive eviction, 40 GPU-routed layers, automatic prompt scheduling, FP16 dense prefill, matrix experts and short windows. Full-vocabulary DFlash 2 stayed loaded even for greedy generation. The speculative requests allowed seven proposals with adaptive verification. The release SHA-256 is `D06D197A42B2204011F046BDE25EF1AD30DF32797E5FBDABB03F3091A124B1CA`.

The prompts ask for eight primes (37 prompt tokens, cap 40) and the mass in bin 17 of a receiving log (614 tokens, cap 256). Answer checks cover the eight numbers in order and 119 grams. They cannot establish general answer quality. The servers report their own token counts and can account differently for the first token and stop token. Strata generated 94–127 log tokens, llama.cpp 139 and the native server 111. Comparing time to finish and token throughput answers different questions. This is a single-request comparison of complete configurations. It does not isolate a HIP versus Vulkan effect or predict multi-user speed.

## Reproduce on this machine

The [Windows runner](../../../tools/bench_windows.ps1) uses the project’s local model and reference engine directories. See [Strata setup](amd-strata.md) for the pack. Unload other engines first. Each invocation uses localhost port 8765, saves its launch settings and logs under `artifacts/results`, and stops the test server. Choose a fresh run name and CSV filename for every repetition. The 120 and 143 averages are experimental settings for this adapter, not hardware requirements.

```powershell
cargo build --release --locked --offline
cargo test --release --locked --offline --lib -- --ignored --test-threads=1 interleaved_expert_parity resident_overlap interleaved_log_routing
$env:MOE_EXPERT_OVERLAP_FILE = "artifacts/results/new-paired.jsonl"
$env:MOE_CASE = "log"
$env:MOE_SLOTS = "120"
$env:MOE_DRAFT = "7"
$env:MOE_ROUNDS = "4"
cargo test --release --locked --offline --lib compare_expert_overlap -- --ignored --nocapture
python tools/summarize_grouped_prefill.py --overlap artifacts/results/new-paired.jsonl --csv artifacts/results/new-paired.csv

foreach ($mode in 'llama','strata','profiled','overlap','resident','resident-serial') {
    .\tools\bench_windows.ps1 -Mode $mode -Run new-143 -Slots 143 -DraftFirst:($mode -in 'overlap','resident-serial')
}
foreach ($mode in 'profiled','overlap') {
    .\tools\bench_windows.ps1 -Mode $mode -Run repeat-143 -Slots 143 -DraftFirst:($mode -eq 'profiled')
}
foreach ($mode in 'resident','profiled','overlap') {
    .\tools\bench_windows.ps1 -Mode $mode -Run new-120 -Slots 120 -DraftFirst:($mode -ne 'profiled')
}
python tools/summarize_resident.py artifacts/results/new-143 artifacts/results/repeat-143 artifacts/results/new-120 --csv artifacts/results/new.csv
```

In the web console, use **Load model → Expert storage** and **Prompt weight transfers**. The corresponding native CLI options are `--cache-layout resident` and `--overlap-transfers`. Overlap requires matrix experts and GPU prompt routing. Separate transfers remain the default. Both optimizations are optional. The installed console's 8,192-token shared pool and automatic concurrency differ from the single-request benchmark.
