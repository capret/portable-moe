# Adaptive VRAM and tiered Qwen4 expert caching

**Choose adaptive sizing on unfamiliar devices or when desktop memory demand changes.** On the tested 9070 XT, fixed 120 average slots gave the fastest log decode in the final comparison. The two adaptive profiled launches achieved 99.62 and 104.33 tokens/s with DFlash 2. Limiting expert RAM to 11,080 MiB and using the resident layout achieved 97.16 tokens/s. That setting saved 1,400 MiB of packed host payload compared with all 40 banks.

[Final 80 timed requests](../data/amd-adaptive.csv) · [Initial 80](../data/amd-adaptive-initial.csv) · [Recovery experiments, 80](../data/amd-adaptive-recovery.csv) · [Windows runner](../../../tools/bench_windows.ps1)

## Final comparison

13–14 December 2026, Radeon RX 9070 XT 16 GB. Rates are median tokens/s. Log prefill and elapsed time refer to DFlash 2 runs. Elapsed time includes console-side request work and any resize before prefill. Host MiB gives the maximum packed payload of the selected placement. Active slots are observed at the measured requests, excluding the startup allocation and warm-ups.

| Configuration | Startup slots | Active slots | GPU-routed layers | Host MiB | Log prefill | Log greedy | Log DFlash | Log elapsed (s) | Primes DFlash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive, profiled, first launch | 5,680 | 3,836–4,246 | 40 | 12,480 | 1,128.10 | 79.93 | 99.62 | 1.664 | 215.98 |
| Adaptive, resident, 11,080 MiB cap | 4,160 | 4,160 | 37 | 11,079.7 | 1,135.63 | 74.12 | 97.16 | 1.685 | 232.35 |
| Adaptive, profiled, second launch | 4,160 | 4,160 | 40 | 12,480 | 1,146.15 | 83.31 | 104.33 | 1.600 | 251.50 |
| Fixed 120 per layer on average, profiled | 4,800 | 4,800 | 40 | 12,480 | 1,177.47 | 83.89 | 106.46 | 1.564 | 261.16 |

The controller chose a 2,038 MiB reserve from the reported heap on this card. The first uncapped adaptive load released 2,100 slots and restored 256 across 24 checks. Its resize copies totaled 741 MiB. The second uncapped load and the capped load both retried allocation twice and settled at 104 slots per layer on average. The capped run used 35 complete host banks, two fully resident layers and three streamed layers. It served 1,856 stream hits and 5,432 logical GGUF reads. At equal GPU capacity the capped configuration gave up 6.9% of DFlash log throughput.

No final run reported a skipped resize or an unmet reserve after the controller acted. Zero headroom was covered by a dedicated regression test. We did not observe zero in the timed samples of the final build. The before-and-after runs varied in background memory use and kernel timing. The results support using a reserve and tracking adjustments. They cannot establish that every launch will avoid slowdowns.

All 240 timed answers across three builds passed the answer, cache and timing checks. For each prompt every native run produced the same token IDs. The log generated 111 tokens and the primes prompt generated 26. The final executable SHA-256 is `B98E0231EB560BBAF879B20DBACC06CA03DCABA9ADDD4B00CCAEAC0C9C75DB6A`. Local raw requests are in the `budget-final`, `budget-repeat` and `budget-control` folders under `artifacts/results`.

## What the RAM cache changed

The first implementation used least-recently-used replacement. The revised version counts repeated demand and ages the counts. To match the earlier run's actual placement, the final comparison requested 107 average slots explicitly. Both loads kept the same 4,280 GPU slots, two permanent layers and 36 host banks. The final two layers shared 131 packed RAM entries. The host payload stayed below 11,392 MiB. The earlier automatic run never resized after loading.

| Over the same 24 requests, including warm-ups | Initial | Revised |
| --- | ---: | ---: |
| RAM hits on the two streamed layers | 505 | 1,744 |
| Logical GGUF reads | 4,327 | 3,088 |
| RAM share of 4,832 streamed lookups | 10.5% | 36.1% |
| RAM evictions | 2,182 | 193 |
| Greedy log decode, tokens/s | 73.67 | 75.13 |
| DFlash log decode, tokens/s | 94.67 | 96.40 |

All paired measured requests matched on generated tokens, GPU prompt fills and decode misses. Logical GGUF accesses fell by 28.6% and evictions by 91.2%. The first DFlash log measurement in the revised run fell to 80.71 tokens/s. Timing differences across these two loads are small enough that more runs are needed to establish a throughput gain. The reduction in accesses is the clearer result. Streaming can cost speed because the host must schedule the remaining layers and stage misses. Leave the host limit blank when memory is available.

## Why recovery changed during testing

Two earlier versions produced [80 initial trials](../data/amd-adaptive-initial.csv) and [80 recovery trials](../data/amd-adaptive-recovery.csv). These include slow runs. The fixed 120 control reached 103.73 DFlash tokens/s on the log. The first adaptive policy restored up to 128 slots **on every check** after three high readings. In one profiled process, 24 requests caused 3,501 MiB of pool copies. Requiring a new eight-reading interval between increases lowered that figure to 723 MiB in another launch. Available memory differed between processes, so this comparison illustrates the behavior without isolating a causal effect.

A repeat with the longer recovery interval exposed another issue. The driver repeatedly reported zero available bytes. The old check would not shrink a layer unless it could first prove that both pool buffers would fit. This blocked 239 attempted replacements before recovery. Log decode fell to a median of 40.40 DFlash tokens/s, with a minimum near 37.5. The final code handles that condition by trying the smallest shrinking replacement under an allocation error scope. Successfully shrinking a layer frees space for the next one. The controller credits only the net difference between the allocations. The test below simulates this case safely.

The initial and recovery files correspond to executable SHA-256 hashes `3BD65610E88917C27AF49147229D78EB1FB1567F5BA1B25E434FF7269C54AE1C` and `DD6354DEE8A9F17A2803F918943CF9B8C63A9747A0E5BA5C580EF43D02139EF1`. The earlier transfer study and the reference engines are covered in [the three-engine comparison](amd-resident.md).

## Regression checks on the RX 9070 XT

The [GPU replay](../../../src/qwen4/adaptive.rs) used a 4,480-slot layout with three resident layers, 39 GPU-routed layers and a 160 MiB allowance beyond the whole banks. We injected a zero available-memory reading and recovery readings while resizing real GPU buffers. The controller released 946 slots, later restored all 946, copied 4,396 MiB of surviving weights, and reported no allocation skips. It generated the same complete log output before, during and after the change. We also invalidated the streamed layer's GPU cache and confirmed RAM hits. A second test simulated a low budget after touching new GPU buffers and verified that all 40 trial pools were replaced. Neither test attempted to exhaust the device.

Standard checks passed with 97 Rust tests, 19 Python tests, Clippy, rustfmt, TypeScript and the production web build. The GPU-specific replay and allocation retry tests were run separately.

A separate HTTP check selected adaptive sizing, the resident layout, an 11,080 MiB expert limit and elastic experts through the load API. With an 8,192-token FP16 KV pool it completed eight concurrent counting requests of 80 tokens each. Each started with the expected number. The scheduler reached 32 rows, checked the budget once at the idle boundary and borrowed at most 80 extra slots above its 3,800-slot base. The streaming tier logged 131 hits. No backed KV pages remained afterward, and the model unloaded successfully.

## How the memory limits work

**[VRAM budget](../../../src/qwen4/budget.rs).** Fixed numeric sizes and `--slots auto` retain their existing behavior. `--slots adaptive` starts with a reserve of one eighth of the largest device-local heap in whole MiB, clamped to 512–4,096 MiB. An explicit `--vram-reserve-mib` overrides it. Sizing considers the driver's current process budget, the adapter's dedicated usage counter when available, binding limits, future KV growth, the minimum layout and a 128 MiB planning margin. The loader touches each trial pool, then checks the remaining space and backs off if necessary. On shared-memory devices the planner also charges host expert storage. If the Vulkan budget extension is unavailable, adaptive mode with no explicit reserve uses the minimum layout. There is no reliable pressure tracking on that fallback. The original automatic mode still requires its counters.

**[Runtime adjustment](../../../src/qwen4/adaptive.rs).** At the start of a request, or before admission to an idle batch, the controller checks the current budget. It does not poll or resize during generation. It subtracts unbacked KV commitments and excludes borrowed slots from the base. Under pressure it shrinks layers with the most capacity above their layout floor. It protects fully resident layers and returns outstanding KV loans before changing the base. The old and new layer buffers coexist until the surviving weights have been copied. Shrinks start with the smallest replacement under a scoped out-of-memory check, even if the driver reports zero free bytes. The controller stops on a failed allocation and keeps that layer’s original buffer. Growth additionally requires transient headroom. The counters report skipped changes and the estimated unmet reserve. Recovery restores up to 128 slots across the model after each interval of eight healthy readings with at least 512 MiB of extra headroom. Growth stops at the last successful startup allocation. The controller cannot prevent all out-of-memory failures or react instantly to a competing process during a long request.

**[Host tiers](../../../src/qwen4/tiers.rs).** The GPU expert pool handles hits first. A fully resident GPU-routed layer needs no host bank. Under `--expert-host-mib`, each other GPU-routed layer takes one immutable 312 MiB host-visible bank. The remaining layers use CPU routing and GPU expert arithmetic. The remaining RAM allowance is divided into whole 1,277,952-byte slots across those layers. A GPU miss can then reuse a packed RAM entry or read the original memory-mapped GGUF. Prompt scans can hit the stream cache without displacing decode entries. Replacement favors repeated demand, retains the older entry on a frequency tie, and halves the scores after 256 decode lookups per layer. No repacking on disk or change of quantization is required.

The limit covers packed bank and stream payload. The OS page cache, temporary staging, other model weights, allocator overhead and KV buffers are separate. A GGUF read here means a logical access to mapped weights. It does not imply a physical disk read. The bank count depends on the initial placement. The runtime resizes GPU slots, keeping that placement fixed until reload.

## Test setup

Windows, RX 9070 XT, native Rust wgpu/Vulkan on adapter 0, Qwen4-35B-A3B Q2_K, 2,048-token context, FP16 KV, one request at a time. All configurations used adaptive expert eviction, FP16 dense prefill, matrix prompt experts, short windows, overlap enabled and up to 40 GPU-routed layers. The full-vocabulary DFlash 2 drafter stayed loaded for both greedy and speculative runs. DFlash used up to seven proposals with adaptive verification.

One warm-up per prompt and draft mode preceded five measured requests. Each process used its own fresh model load. The 37-token prompt requested the first eight primes. The 614-token log requested 119 grams. Prompt cache reuse and thinking were disabled. The [validator](../../../tools/summarize_resident.py) compares complete generated token lists, verifies the actual transfer path and checks reported memory limits and active-slot accounting. Telemetry is cumulative per model load and includes warm-ups. Token rates and engine times exclude model loading and budget work before prefill. The console elapsed time also includes work outside the prefill and decode timers.

## Reproduction

Use the local checkpoint locations and close or unload other inference engines first. Give each run a fresh directory under `artifacts/results`. The Windows runner selects the native wgpu/Vulkan adapter using `-Adapter`. The Rust cache and sizing code does not depend on Windows or a GPU vendor. The measured profile uses optional matrix and FP16 features. On a device without those features, start from the standard kernels and separate transfers. Adapters with smaller storage bindings may need a fixed uniform slot count and host scheduling.

```powershell
cargo fmt --check
cargo test --locked --offline
cargo clippy --locked --offline --all-targets -- -D warnings
python -m unittest discover -s tools
pnpm --dir web build
cargo build --locked --offline --release
cargo test --release --offline --locked --lib -- --ignored --nocapture --test-threads=1 tiered_pressure_replay retry_replaces_all_trial_pools

.\tools\bench_windows.ps1 -Mode overlap -Run new-check -Slots adaptive -DraftFirst
.\tools\bench_windows.ps1 -Mode resident -Run new-check -Slots adaptive -ExpertHostMiB 11080
.\tools\bench_windows.ps1 -Mode overlap -Run new-repeat -Slots adaptive
.\tools\bench_windows.ps1 -Mode overlap -Run new-control -Slots 120 -DraftFirst
python tools/summarize_resident.py artifacts/results/new-check artifacts/results/new-repeat artifacts/results/new-control --csv artifacts/results/new-trials.csv

# Match the streamed layout used for the RAM policy comparison.
.\tools\bench_windows.ps1 -Mode resident -Run new-cache -Slots 107 -ExpertHostMiB 11392 -DraftFirst
```

The console supports `expert_slots` (numeric, `"auto"` or `"adaptive"`), `expert_host_mib` and `vram_reserve_mib` on a load request to `POST /api/model`. The last two fields accept null to clear an override. See `native.cache_plan` for initial placement and `native.cache_runtime` for live counters at `GET /api/state`.
