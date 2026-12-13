# Adaptive DFlash 2 verification on the RX 9070 XT

Qwen4-35B-A3B Q2_K on native Rust and wgpu/Vulkan gained **26.7% in pooled decode throughput** with a seven-token limit and **9.8% with Auto** when it shortened low-confidence drafts. All 144 timed generations and 36 warm-ups matched the nine greedy controls on every output ID and end-of-sequence flag. These results compare two settings of the same engine on one Windows machine.

## What changed

[DFlash 2](../../../src/qwen4/draft.rs) still proposes seven tokens. Its selector already reads the top 16 candidates for each position. The CPU computes the winning candidate's softmax share among the 16 adjusted scores. No extra GPU readback or model weights are needed.

The [window policy](../../../src/qwen4/speculation.rs) first respects the requested length, remaining output budget and first proposed stop token. For a prefix of length *i*, multiply confidence scores through *i* to estimate how likely the entire prefix is to survive. These estimates guide scheduling. They are not calibrated target probabilities.

1. Leave blocks with fewer than three eligible guesses alone.
2. Add the first three prefix estimates. If the sum is below 0.55, run one ordinary target step. Auto still charges the cost of drafting.
3. Otherwise, the anchor and first three proposals fit one four-row projection tile. Keep the remaining guesses when their summed prefix estimates are at least 9% per additional row times the expected short-block advances (one guaranteed advance plus the sum in step 2).

The cutoffs are heuristics informed by local profiling. Full verification remains the compatibility default. [Auto](amd-auto-draft.md) decides whether to call DFlash at all. Adaptive verification decides how many of its guesses to send to Qwen4. [Draft vocabulary](amd-draft-vocab.md) controls which tokens DFlash scores and stayed full throughout these tests. Every accepted token and the next prediction come from the ordinary full-vocabulary target check. Shortening a block changes the next draft's starting position.

## Measurements

The [timing CSV](../data/amd-verify-window-trials.csv) includes round-zero controls and warm-ups. Each table entry pools the decode advances over four timed rounds and divides by their total decode seconds. Each configuration advanced **3,132** positions in 36 generations. Prefill predicts the first output token. Decode includes the subsequent stop decision if the target reaches it. Loading, tokenization, HTTP and rendering are excluded.

| Workload | 7 full | 7 adaptive | Change | Auto full | Auto adaptive | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prime list | 173.59 | 173.93 | +0.2% | 165.80 | 164.83 | −0.6% |
| Receiving log | 59.45 | 82.68 | +39.1% | 70.70 | 84.88 | +20.1% |
| Rust common prefix | 123.76 | 136.90 | +10.6% | 123.55 | 133.45 | +8.0% |
| Violin maker story | 47.23 | 67.08 | +42.0% | 71.20 | 73.28 | +2.9% |
| JSON squares | 208.09 | 207.90 | −0.1% | 186.60 | 186.19 | −0.2% |
| Sunset, English | 68.59 | 85.54 | +24.7% | 71.20 | 78.27 | +9.9% |
| Sunset, Chinese | 53.05 | 74.42 | +40.3% | 72.73 | 74.09 | +1.9% |
| Python grouping | 125.77 | 142.79 | +13.5% | 112.75 | 123.80 | +9.8% |
| Arithmetic, Chinese | 105.99 | 114.95 | +8.5% | 90.69 | 116.42 | +28.4% |
| **Pooled tok/s** | **80.17** | **101.56** | **+26.7%** | **91.03** | **99.92** | **+9.8%** |

The two prime and JSON workloads kept every eligible proposal in both settings. Their small speed differences are consistent with run-to-run timing noise. The two schedules each won all four pooled rounds with adaptive verification enabled. Six English prompts were used while inspecting selector scores. Python and both Chinese prompts were additional checks. This small set cannot predict performance for all conversations.

| Schedule | Window | Decode s | Prefill + decode s | Target rows | Expert transfers | Accepted / checked | Blocks shortened / calls | Skipped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | Full | 39.07 | 49.88 | 8,076 | 231.03 GiB | 2,084 / 7,028 | 0 / 1,040 | 0 |
| 7 | Adaptive | 30.84 | 41.64 | 4,936 | 169.70 GiB | 2,052 / 3,856 | 796 / 1,072 | 3,392 |
| Auto | Full | 34.41 | 45.21 | 4,579 | 173.04 GiB | 1,371 / 2,818 | 0 / 406 | 0 |
| Auto | Adaptive | 31.35 | 42.15 | 4,052 | 157.12 GiB | 1,575 / 2,495 | 321 / 563 | 1,391 |

Expert transfers are cumulative decode cache fills in GiB. The seven-token comparison saved 38.9% of the target rows and 26.5% of weight transfers. With Auto, shorter blocks made drafting worthwhile more often, so calls rose while target rows fell. The skipped count measures candidates removed from actual drafts, after the length and stop limits. It differs from the change in total rows because the schedules make different numbers of calls. For these neural runs the row count equals advances plus checked proposals minus accepted proposals.

## GPU timestamps

A [separate profiling run](../data/amd-verify-window-profile.csv) measured the mean GPU time in milliseconds per request over two measured rounds. These timings cover target decode. They were excluded from the speed tables. The routed-expert stage includes the expert projections and any grouped routing waves. For ordinary single-wave layers, the mixing and routing stage includes the cache fill. These counters cannot isolate transfer latency alone.

| Workload | Schedule | Routed experts full | Routed experts adaptive | Mixing and routing full | Mixing and routing adaptive |
| --- | --- | ---: | ---: | ---: | ---: |
| Receiving log | 7 | 307.46 | 142.51 | 415.53 | 336.20 |
| Receiving log | Auto | 182.58 | 127.91 | 429.80 | 348.63 |
| Story | 7 | 541.40 | 313.42 | 415.28 | 346.16 |
| Story | Auto | 269.16 | 249.55 | 432.17 | 430.86 |

## Reproduce

Use the [local model and DFlash 2 checkpoints](amd-dflash.md) and unload other model instances. The [paired harness](../../../src/qwen4/bench.rs) uses all 40 GPU routing banks, the adaptive expert cache with a profiled 64-slot average, automatic prompt routing, FP16 dense prefill and matrix prompt experts. It keeps expert banks loaded, resets their logical residency before every request and disables prompt reuse. Each prompt gets a greedy control followed by a warm-up for each configuration. Each timed round alternates the order within each pair. The output cap is 96 tokens, or 40 for primes.

Run from the project root in PowerShell. Choose fresh filenames for each rerun. The JSONL includes text and IDs. The CSV export checks those IDs, stop flags, counters and trial pairings and saves only measurements.

```powershell
$env:MOE_CASE = 'primes,log,code,story,json,explain,zh,python,zh_math'
$env:MOE_MAX_TOKENS = '96'
$env:MOE_WINDOW_VOCAB = 'full'
$env:MOE_ROUNDS = '4'
$env:MOE_PAIR_PROFILE = '0'
$env:MOE_WINDOW_FILE = 'artifacts/window.jsonl'
cargo test --release --locked --lib compare_verify_window -- --ignored --nocapture
python tools/summarize_draft_vocab.py $env:MOE_WINDOW_FILE --window --csv artifacts/window.csv

$env:MOE_CASE = 'log,story'
$env:MOE_ROUNDS = '2'
$env:MOE_PAIR_PROFILE = '1'
$env:MOE_WINDOW_FILE = 'artifacts/window-profile.jsonl'
cargo test --release --locked --lib compare_verify_window -- --ignored --nocapture
python tools/summarize_draft_vocab.py $env:MOE_WINDOW_FILE --window --csv artifacts/window-profile.csv
```

For an interactive comparison, see [Adaptive verification](../../guides/native.md#adaptive-verification). The live cache stays warm between requests, so the console can produce different rates. Reports expose `verify_window`, `trimmed_blocks`, `skipped_proposals` and `decode_rows`. The pre-existing `gpu_verify_rows` counts multi-row batches with GPU routing, while `decode_rows` includes every target row after prefill.
