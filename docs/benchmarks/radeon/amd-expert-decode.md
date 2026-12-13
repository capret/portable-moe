# Routed expert decode on the RX 9070 XT

The experimental `--short-windows` setting now also optimizes direct expert work during greedy decoding and speculative verification. In the matched trials on 13 December 2026, pooled DFlash 2 decode increased **2.51%** (114.33 to 117.19 tokens/s) and pooled greedy decode increased **0.99%** (75.71 to 76.46 tokens/s). Only the routed expert kernels changed between the two variants. Both include the [previous short-window projections and DeltaNet verifier](amd-short-windows.md).

## End-to-end results

Rates are median target decode tokens/s across four timed rounds. Each time column is the median of prefill plus decode plus the last GPU wait, in milliseconds. The story measurement is a new, complete run. It does not use any interrupted trials from the earlier experiment.

| Prompt | Draft | Output tokens | Previous | Updated | Change | Previous time | Updated time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primes | DFlash 2 | 26 | 188.51 | 193.70 | +2.75% | 297.92 | 295.03 |
| Receiving log | DFlash 2 | 112 | 96.26 | 98.12 | +1.94% | 1,721.52 | 1,700.83 |
| JSON squares | DFlash 2 | 191 | 248.52 | 258.21 | +3.90% | 985.20 | 956.52 |
| Violin maker story | DFlash 2 | 188 | 76.89 | 78.53 | +2.13% | 2,655.35 | 2,604.45 |
| Primes | Off | 26 | 74.65 | 75.29 | +0.85% | 509.21 | 505.93 |
| Receiving log | Off | 112 | 75.94 | 76.75 | +1.06% | 2,027.48 | 2,012.70 |

All 24 timed pairs had lower decode time with the updated kernels. The 72 requests, including warmups and profiles, matched their respective control's output token IDs and EOS decision. Greedy and DFlash 2 matched each other on the two shared prompts. Cache misses, verification widths, proposal counts, accepted counts and per-width expert reuse histograms matched within each comparison. The small sample and single GPU limit generalization, especially for changes near 1%.

The separate DFlash 2 GPU profiles show a larger saving inside the routed expert stage. That stage went from 168.31 to 144.26 ms on the log and from 162.58 to 135.93 ms on JSON. The rest of the model and draft work still contribute to decode time.

[DFlash 2 trials](../data/amd-expert-decode-dflash.csv) · [Greedy trials](../data/amd-expert-decode-greedy.csv) · [Benchmark harness](../../../src/qwen4/bench.rs) · [Validator](../../../tools/summarize_windows.py)

## Kernel choice

- [Q2_K gate and up](../../../src/qwen4/kernels/expert_decode.wgsl) reads four quantization blocks ahead and reduces both projections together in FP32. The two values share a synchronization point at each reduction level.
- [Q4_K down](../../../src/qwen4/kernels/subgroup.wgsl) assigns 16 lanes to each output column. A 64-invocation workgroup writes four columns. Each lane combines four of the reference partials, preserving the original reduction tree. Finite-range clamps retain FP32 rounding boundaries on the tested driver. On adapters without suitable 32- or 64-lane subgroups the original down kernel remains active.
- [Dispatch selection](../../../src/qwen4/layer.rs) reuses the existing weight bindings and job layout. It applies to direct decode dispatches for one to eight target rows, including host-scheduled partial waves. Prompt work and indirect multi-wave planning retain the existing paths. The ordinary engine default remains unchanged.

### When do cooperative matrices help?

One isolated layer with 64 real resident experts and synthetic activations measured these median GPU times in microseconds for gate/up plus down. Reuse is the number of tokens assigned to each selected expert. At eight rows and reuse four, for example, 16 experts each process four tokens. Each sample times four repetitions of each projection. Nine samples rotate the three kernels after warmup. The padded matrix timings exclude planning and packing costs.

| Target rows | Reuse | Previous FP32 | Updated FP32 | Padded 16-row matrix |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 25.93 | 20.31 | 109.27 |
| 4 | 1 | 78.45 | 62.61 | 171.33 |
| 4 | 4 | 89.33 | 73.27 | 97.40 |
| 8 | 1 | 156.45 | 124.73 | 330.97 |
| 8 | 2 | 152.84 | 120.40 | 173.10 |
| 8 | 4 | 153.62 | 121.29 | 111.17 |
| 8 | 8 | 153.69 | 121.85 | 96.44 |

In the four DFlash 2 profiles, the eight-row passes selected 43,095 distinct experts when counted separately per layer and pass. Mean reuse was 1.90 rows per selected expert. Only 5,218 selections (12.1%) served four or more rows. The matrix path was slower at the common low reuse levels and rounding changed some values. We retained matrix acceleration for prompt processing. A future hybrid would need to cover the extra scheduling and dispatch cost.

| Eight-row pass reuse | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Expert selections | 24,182 | 9,358 | 4,337 | 2,444 | 1,329 | 770 | 430 | 245 |

The updated FP32 path matched the reference bit for bit in all ten resident routing patterns. A separate test on layers 0, 21 and 39 checks sparse waves at all widths from one to eight, including the fallback down kernel, inactive ranks and hidden values. These checks apply to the tested adapter and data. [GPU timings](../data/amd-expert-decode-tiles.csv) · [Fixtures](../../../src/qwen4/expert_kernel/decode_tests.rs)

## Reproduction

Windows, AMD Radeon RX 9070 XT 16 GB, native wgpu/Vulkan, Qwen4-35B-A3B Q2_K with the RadixArk DFlash 2 checkpoint loaded for both schedules. The engine used adaptive eviction, a profiled pool of 5,720 expert slots, 40 GPU routing layers, FP16 dense prefill and matrix prompt experts. DFlash 2 used full vocabulary and adaptive verification with a seven-token limit. The mixed-routing smoke test used 64 slots per layer and eight GPU layers and is excluded above.

Each trial starts with cleared logical expert residency and zero cached prompt tokens. Variant order alternates. Round 0 warms the kernels and round 5 collects timestamps and expert use counts. Pooled rates divide the sum of target steps by total decode time plus the final GPU waits across timed requests. A step count includes the EOS decision and excludes the prediction from prefill. Loading, HTTP and tokenization are outside the timed request.

Run the small tests separately so the matrix fixture can request the necessary GPU features on startup.

```powershell
cargo test --release --offline --locked --lib decode_expert_sparse_waves -- --ignored
$env:MOE_DECODE_TILES_FILE = "artifacts/results/tiles-new.csv"
cargo test --release --offline --locked --lib time_decode_experts -- --ignored --nocapture
```

The full benchmark needs the local model and drafter. The 40 routing banks use 12.19 GiB of host-visible storage. Choose new filenames for each run. For the greedy measurements change `MOE_DRAFT` to `0` and `MOE_CASE` to `primes,log`. The recorded DFlash 2 data combines the three-prompt run and a separate story run with the same configuration.

```powershell
$env:MOE_SHORT_WINDOW_FILE = "artifacts/results/expert-decode-new.jsonl"
$env:MOE_COMPARE_DECODE_EXPERTS = "1"
$env:MOE_ISOLATE = "0"
$env:MOE_CASE = "primes,log,json,story"
$env:MOE_DRAFT = "7"
$env:MOE_GPU_LAYERS = "40"
$env:MOE_SLOTS = "143"
$env:MOE_ROUNDS = "4"
$env:MOE_MAX_TOKENS = "256"
cargo test --release --offline --locked --lib compare_short_windows -- --ignored --nocapture --test-threads=1
python tools/summarize_windows.py $env:MOE_SHORT_WINDOW_FILE --cases $env:MOE_CASE --csv artifacts/results/expert-decode-new.csv
```
