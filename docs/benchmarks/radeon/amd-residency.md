# Adaptive expert residency on the Radeon RX 9070 XT

Adaptive eviction reduced the volume of expert weights transferred during decode by **2.2% to 14.0%** on the tested prompts. Throughput differences were small. The project keeps LRU as its default and provides adaptive eviction as an option.

## Enabling it

Use `--cache-policy adaptive` with either `native` or `console --native`. It works independently of `--gpu-route-layers`. The CLI defaults to CPU routing. The example console below enables GPU routing for all 40 layers, which requires the [extra host-visible storage](../../guides/gpu-routing.md). Run one model at a time.

```powershell
cargo run --release --locked -- native --cache-policy adaptive --tokens 8 --profile
cargo run --release --locked -- console --native --cache-policy adaptive --gpu-route-layers 40 --port 8748
```

**Chat → Settings → Adaptive expert cache** selects the policy for the next native request. The native API accepts `cache_policy` with `lru` or `adaptive` in a job sent to `POST /api/runs`. Omitting it uses the server's launch setting. The native report includes `cache_policy`, `decode_hits`, `decode_misses` and `decode_uploaded_bytes`. The existing `hits`, `misses` and `uploaded_bytes` still count prefill and decode together.

## How the policy works

Each layer tracks a score for all 256 experts, including those outside VRAM. For each model token the engine multiplies existing scores by 31/32 with integer rounding down. It adds 8,192 per selected expert in prefill and 65,536 in decode. The half-life is about 22 tokens. A new request discounts previous scores by a factor of eight unless it continues the exact stored conversation. A change of policy clears scores and retains the weights already loaded. Verification and replay count as work performed.

The cache evicts the lowest-scoring eligible expert. Ties use recency, then the slot index. An expert required later in the same dispatch stays pinned. A multi-row batch updates scores in token order before grouping by expert. The scheduler processes resident hits first, then orders missing experts from low to high demand. Later waves can leave up to half the slots available to retain popular hits, trading some batch width for fewer evictions. Each requested expert still needs at most one upload per batch.

For single-token GPU routing, Rust sends the 16 lowest-priority candidate slots in the existing routing map. The shader skips hits, fills the selected slots and reports its assignments with the output token. Rust checks the slot decisions against its own policy before scoring that row. No new GPU wait is required. The policy uses the same fixed slot budget per layer and fills only on demand. It does not prefetch weights, transfer capacity between layers or execute experts on the CPU.

## Measurements

Each pair used the same Qwen4-35B-A3B Q2_K checkpoint, 64 slots per layer, one greedy sequence, no drafting, no profiling and no conversation prefix reuse. Each mode received a warm-up. Timings are medians of three runs with order reversed between rounds. Logical residency started empty except for the repeated log, which immediately reused the preceding request's expert slots. All 60 measured outputs matched their controls in token IDs and stopping behavior. The two routing modes agreed on decode misses for each policy.

| Workload | LRU misses | Adaptive misses | Decode bytes saved | GPU routing tok/s, LRU → adaptive | CPU routing tok/s, LRU → adaptive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight primes | 1,054 | 1,031 | 2.2% | 61.57 → 62.13 | 50.13 → 50.94 |
| Receiving log | 6,613 | 6,001 | 9.3% | 58.38 → 59.44 | 46.87 → 46.45 |
| Repeated receiving log | 6,990 | 6,012 | 14.0% | 58.85 → 59.59 | 46.36 → 47.05 |
| Rust code | 8,638 | 8,024 | 7.1% | 63.16 → 63.60 | 50.00 → 50.68 |
| Short story | 5,346 | 4,791 | 10.4% | 65.04 → 65.39 | 53.28 → 54.61 |

One miss transfers 1,277,952 bytes of packed expert payloads. The receiving log produced 110 decode steps with 35,200 selections. Hit rate rose from 81.21% to 82.95%, saving 782,106,624 bytes. The repeated log saved 1,249,837,056 bytes. These counts exclude prefill, dense weights, cache initialization and transfer overhead. They are payload accounting, not measurements of bus activity. GPU routing retained zero per-layer readbacks during decode.

The four workloads were also used to explore decay settings. They are not an independent validation set. The small sample size and run-to-run timing variation make the transfer reduction more conclusive than the speed changes. The repeated CPU-routing trials included a slow adaptive run at 33.68 tokens/s. All trials are retained in the [measurement CSV](../data/amd-residency-trials.csv).

## Reproduce

Unload other models and use a new filename. Set `MOE_GPU_LAYERS` to `0` for the CPU router. Optional `MOE_CASE` accepts a comma-separated subset of `primes,log,code,story`. The separate `trace_residency` test accepts `MOE_TRACE_FILE` for offline analysis of expert IDs from these synthetic prompts.

```powershell
$env:MOE_GPU_LAYERS = "40"
$env:MOE_SLOTS = "64"
$env:MOE_ROUNDS = "3"
$env:MOE_CACHE_FILE = "artifacts/cache-trials.jsonl"
cargo test --release --offline --locked --lib compare_residency -- --ignored --nocapture
Remove-Item Env:MOE_CACHE_FILE, Env:MOE_GPU_LAYERS, Env:MOE_SLOTS, Env:MOE_ROUNDS
```
