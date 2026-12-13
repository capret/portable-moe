# Qwen4 DFlash 2 draft vocabulary on the Radeon RX 9070 XT

**Full is the default.** The compact output head reduces time spent drafting. A draft that misses the next token also forces the target to run more verification steps for the same output. On this card that cost can exceed the savings from scoring fewer rows.

## Reduced compared with Full

In [seven paired workloads](../data/amd-draft-vocab-trials.csv), Auto spent **36.4% less time per proposal call** and delivered **3.3% fewer decode tokens per second** with Reduced. Total prefill plus decode time across 28 Auto requests rose from 40.33 s to 41.36 s. All 112 measured generations and 28 warm-ups matched the corresponding greedy token IDs and end-of-sequence flag.

| Schedule | Vocabulary | Draft ms/call | Calls | Accepted / proposed | Decode tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed 7 | Full | 6.456 | 872 | 1,492 / 5,876 | 65.47 |
| Fixed 7 | Reduced | 4.114 | 948 | 1,416 / 6,356 | 64.16 |
| Auto | Full | 6.296 | 261 | 888 / 1,807 | 78.33 |
| Auto | Reduced | 4.001 | 228 | 732 / 1,576 | 75.77 |

| Workload | Fixed 7 full | Fixed 7 reduced | Auto full | Auto reduced |
| --- | ---: | ---: | ---: | ---: |
| Prime list | 155.34 | 164.60 | 149.95 | 154.09 |
| Receiving log | 53.29 | 55.86 | 62.83 | 64.40 |
| Rust common prefix | 110.77 | 102.64 | 110.41 | 82.53 |
| Violin maker story | 42.49 | 44.36 | 63.24 | 63.33 |
| JSON squares | 185.74 | 184.66 | 167.75 | 165.36 |
| Sunset explanation, English | 61.43 | 66.20 | 62.93 | 63.46 |
| Sunset explanation, Chinese | 47.37 | 39.38 | 63.59 | 63.05 |

The Rust answer began with several tokens outside the base list. Per run, Auto accepted 73 of 129 proposals with Full and 45 of 101 with Reduced, spending more steps in greedy mode. On the Chinese prompt, fixed-seven acceptance fell from 13.4% to 7.2%. Each final Reduced call in this sweep scored 24,001–24,069 distinct rows per position.

## Guarded compared with Full

Guarded is an experimental heuristic motivated by the first sweep. The first proposal call always uses Full. Later calls use Full whenever at least four of the last 32 committed token occurrences fall outside the static base list. Repeated IDs count. The decision runs again on every draft, including after Auto pauses. Auto decides whether to draft, independently of the vocabulary choice.

The [second sweep](../data/amd-guarded-vocab-trials.csv) added Python grouping and a Chinese arithmetic problem. All 144 measured generations and 36 warm-ups matched greedy. **Compare each setting to the Full control in its own sweep.** The machine ran the same Full prompts faster during this second experiment, and the prompt mix changed. Comparing absolute rates across sweeps would overstate the effect.

| Schedule | Vocabulary | Draft ms/call | Reduced / total calls | Accepted / proposed | Decode tok/s | Prefill + decode |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 7 | Full | 5.924 | 0 / 1,040 | 2,084 / 7,028 | 80.00 | 49.98 s |
| Fixed 7 | Guarded | 4.880 | 512 / 1,056 | 2,068 / 7,072 | 81.37 | 49.33 s |
| Auto | Full | 5.816 | 0 / 405 | 1,371 / 2,811 | 90.94 | 45.27 s |
| Auto | Guarded | 4.609 | 240 / 405 | 1,363 / 2,811 | 91.96 | 44.89 s |

| Workload | Fixed 7 full | Fixed 7 guarded | Auto full | Auto guarded |
| --- | ---: | ---: | ---: | ---: |
| Prime list | 174.10 | 181.02 | 165.23 | 171.09 |
| Receiving log | 59.34 | 63.56 | 70.49 | 72.03 |
| Rust common prefix | 123.70 | 118.27 | 122.83 | 127.86 |
| Violin maker story | 47.10 | 47.41 | 71.05 | 71.37 |
| JSON squares | 207.17 | 204.77 | 187.24 | 181.83 |
| Sunset explanation, English | 68.66 | 73.66 | 71.23 | 71.53 |
| Sunset explanation, Chinese | 52.82 | 52.86 | 72.79 | 72.67 |
| Python grouping | 126.12 | 122.99 | 112.68 | 117.74 |
| Arithmetic, Chinese | 105.41 | 106.11 | 90.71 | 90.75 |

Guarded gained **1.7% with fixed seven** and **1.1% with Auto** in pooled decode speed. In Auto, Rust and Python gained 4.1% and 4.5% while JSON lost 2.9%. Both Chinese prompts used the full head on every call. Auto's timing decisions can vary even with identical head selection. For example, Chinese arithmetic ranged from about 86 to 110 tok/s in both Auto configurations. Guarded won three of four pooled Auto rounds. These small changes on one GPU and a few short examples warrant keeping the option experimental.

## What runs on wgpu

- [Basalt's Qwen4 notes](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md#drafting) describe a draft vocabulary with 1,024 conversation rows on eligible packs. They also describe full-head drafting on the published int8-head pack. This test adapts the idea to our Q2_K GGUF and Q8_0 head. It measures our Rust engine alone.
- The [vendored list and license](../../../data/basalt/README.md) supply 24,000 base IDs from English and coding workloads. Our [shortlist](../../../src/qwen4/draft_vocab.rs) adds all unique IDs in the committed conversation, including reused prompt tokens and the current anchor. With a 2,048-token context it holds at most 26,048 IDs. Each request starts fresh. Rejected proposals never enter the list.
- The [WGSL kernel](../../../src/qwen4/kernels/draft.wgsl) reads selected rows of the eight resident Q8_0 buffers. DFlash allocates a 104,228-byte GPU map and reuses existing logit scratch space. The map is uploaded on first reduced use and when the list grows. The top-16 reduction masks unused rows and preserves original token IDs and tie order. Every target prediction and verification still uses the full 248,320 rows.
- The projection test compared every selected logit and top-16 pair against the same rows from the full GPU projection across seven positions and three list sizes. It exercises ties, shard boundaries and stale NaNs. The matrix expert scheduler also falls back to unpadded jobs if padding would overwrite saved DFlash features.

## Console and API

Use **Chat → Settings → DFlash 2** and select **Auto** or a fixed length. **Draft vocabulary** changes proposal scoring for the next request. The request inspector reports the last vocabulary size and average time per call. For Guarded it also shows how often the reduced head ran.

With the [local checkpoints](amd-dflash.md) and the web bundle built, this starts the tested native console configuration. It requires the memory and device capabilities for [GPU routing](../../guides/gpu-routing.md) and [matrix experts](amd-expert-matrix.md). The draft vocabulary also works with the standard expert kernel.

```powershell
cargo run --release --locked -- console --native --dflash --draft-vocab full --gpu-route-layers 40 --cache-policy adaptive --cache-layout profiled --prefill-kernel f16 --prefill-routing auto --expert-kernel matrix --port 8756
```

For native API requests, send `"draft_vocab": "full"`, `"reduced"` or `"guarded"` with `"draft": "auto"` or a length from 1 to 7. The console supplies its configured vocabulary if omitted. `draft_calls` includes calls that predict a stop immediately. `draft_reduced_calls` counts the subset using the shortlist. `draft_vocab_rows` is the number of rows scored per position on the last call, or zero when there were no calls. `draft_ms` includes map preparation, DFlash, scoring, selection and readback. Verification is included in `decode_ms`.

## Reproduce

Unload other inference models first. The [benchmark](../../../src/qwen4/bench.rs) uses the console configuration above with profiling and prefix reuse disabled. Each prompt gets one greedy control, one warm-up per configuration, then four rounds with the order reversed within each pair on alternate rounds. The engine retains the packed weights and resets logical expert residency before every request. Each generation is capped at 96 output tokens, or 40 for primes. Longer outputs may behave differently. The runner checks output IDs, stopping behavior and zero decode routing readbacks.

All speed tables pool decode advances divided by elapsed decode seconds across rounds 1–4. Prefill predicts the first token. A subsequent end-of-sequence decision counts as an advance. Draft time per call divides total draft milliseconds by total calls. Round zero contains controls and warm-ups only. A match with greedy checks decoding consistency on these examples, without evaluating answer quality.

Use fresh output paths for each run. The JSONL files include the generated text and IDs. The linked CSVs contain the counters and timings.

```powershell
cargo test --release --locked --lib reduced_draft_head_matches_full_projection -- --ignored --nocapture
cargo test --release --locked --lib verify_neural_chat -- --ignored
$env:MOE_ROUNDS = '4'
$env:MOE_MAX_TOKENS = '96'
$env:MOE_CASE = 'primes,log,code,story,json,explain,zh'
$env:MOE_VOCAB_VARIANT = 'reduced'
$env:MOE_VOCAB_FILE = 'artifacts/reduced-comparison.jsonl'
cargo test --release --locked --lib compare_draft_vocab -- --ignored --nocapture
$env:MOE_CASE += ',python,zh_math'
$env:MOE_VOCAB_VARIANT = 'guarded'
$env:MOE_VOCAB_FILE = 'artifacts/guarded-comparison.jsonl'
cargo test --release --locked --lib compare_draft_vocab -- --ignored --nocapture
python tools/summarize_draft_vocab.py artifacts/reduced-comparison.jsonl --csv artifacts/reduced-comparison.csv
python tools/summarize_draft_vocab.py artifacts/guarded-comparison.jsonl --csv artifacts/guarded-comparison.csv
```
