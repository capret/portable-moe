# Tuning Qwen4 expert residency at 143 slots per layer

On 13 December 2026 we compared two layer allocations in the native Rust engine on Windows, wgpu and Vulkan, using the Radeon RX 9070 XT 16 GB. Both runs used Qwen4-35B-A3B Q2_K, adaptive eviction, FP16 prefill, matrix prompt experts, short-window decode, all 40 GPU routing banks and the full DFlash 2 vocabulary.

## Results

The tuned profile moves **254 of 5,720 expert slots** between layers. Both layouts allocate exactly 7,309,885,440 bytes (6.81 GiB) for expert slots. The host-visible routing banks still occupy 12.19 GiB. No additional model files or per-user profiles are involved.

**Transfer volume fell, with little change in throughput.** Across eight prompts, pooled DFlash 2 decode moved from 167.20 to 167.44 tokens/s (+0.14%). Greedy decode moved from 98.99 to 99.01 (+0.02%). These changes are too small to claim a reliable speedup. For the three prompts used in the [previous projection comparison](amd-packed-verification.md), primes, receiving log and JSON, both DFlash 2 layouts measured 193.47 tokens/s in this run.

The test used one warmup and four timed pairs per prompt and mode, reversing the order between timed rounds. Both variants used the same loaded engine and host banks. The benchmark released earlier GPU pools before allocating replacements, outside the timed requests. All 160 requests matched token IDs and EOS by prompt. At fixed drafting, both layouts used the same verification widths, proposal counts, acceptance counts and prompt fills. Every measured decode miss count agreed with offline replay. There were no per-layer decode readbacks.

Pooled throughput divides the sum of generated tokens plus EOS minus one prediction per request from prefill by the sum of decode time and final GPU waits. Wall time includes prefill and excludes model loading. The table of prompt results uses medians.

One decode cache miss fills one 1,277,952-byte expert. The counts below are per pass over all eight prompts, with cold logical residency and prefill before each request. The payload excludes dense weights, prefill fills, command buffers and PCIe overhead.

| Decode mode | Previous misses | Tuned misses | Payload saved | Change in bytes |
| --- | ---: | ---: | ---: | ---: |
| DFlash 2 | 15,899 | 15,565 | 426.84 MB | −2.10% |
| Greedy | 14,004 | 13,686 | 406.39 MB | −2.27% |

## Workload differences

The last three prompts were held out of calibration. Together they saved 50 DFlash fills (0.75%) and 42 greedy fills (0.74%). The Chinese explanation alone needed 24 more DFlash transfers and 16 more greedy transfers. These results depend on the prompts and the GPU.

| Prompt | DFlash misses, old → new | DFlash tok/s, old → new | Greedy misses, old → new | Greedy tok/s, old → new |
| --- | ---: | ---: | ---: | ---: |
| Primes | 824 → 824 | 230.02 → 231.21 | 741 → 741 | 94.95 → 94.69 |
| Receiving log | 1,863 → 1,785 | 115.21 → 115.36 | 1,496 → 1,415 | 97.56 → 97.66 |
| Rust code | 3,193 → 2,994 | 220.84 → 222.29 | 2,929 → 2,742 | 98.83 → 99.02 |
| JSON squares | 1,885 → 1,875 | 310.86 → 310.83 | 1,890 → 1,879 | 100.51 → 100.43 |
| Sunset explanation | 1,497 → 1,500 | 117.90 → 117.78 | 1,252 → 1,255 | 99.35 → 99.36 |
| Chinese explanation | 2,103 → 2,127 | 104.91 → 104.93 | 1,723 → 1,739 | 99.64 → 99.53 |
| Python code | 2,380 → 2,315 | 205.74 → 206.16 | 2,116 → 2,069 | 98.47 → 98.45 |
| Chinese math | 2,154 → 2,145 | 166.52 → 166.62 | 1,857 → 1,846 | 98.92 → 99.04 |

[Per-request measurements](../data/amd-large-cache-trials.csv) · [Previous and tuned layer capacities](../data/amd-large-layout.csv)

We also checked the standalone release against the fitted profile. All 40 allocated layer sizes matched. The 614-token receiving log produced the same 112 output token IDs and EOS as the paired run, including the answer of 119 grams. The release recorded 1,785 decode misses and 63 accepted proposals.

## What changed

The [planner](../../../src/qwen4/layout.rs) preserves the previous allocation at averages of 64 through 96. Above 96 it interpolates to the measured distribution at 143, then to 256 experts per layer. Largest-remainder rounding preserves the total slot budget. The largest pool at 143 grows from 167 to 184 experts and the smallest shrinks from 131 to 104. All still fit an eight-row verification batch. The automatic memory planner still checks each binding against the device limit and preserves the requested reserve. We tested allocation arithmetic across the entire range and measured GPU performance at 143 only.

This affects `--cache-layout profiled`. Uniform allocation and both eviction policies retain their previous behavior. The console shows the layer capacities in **Expert routing** after loading. Earlier benchmarks with profiled averages above 96 used the previous allocation.

## How we selected the profile

We captured post-prompt occupancy and the exact top-eight selections for each layer and target step. The [offline replay](../../../src/qwen4/cache/replay.rs) kept all selections in a verification window pinned together. It reproduced all baseline miss counts before calibration. A first access after prefill to an expert absent from that layer is unavoidable for that starting cache. A larger pool in the right layer can keep that expert through prefill or prevent a later reload.

First we varied score decay, initial prompt weight, credit for rejected proposals and credit for lower-ranked experts. On the five calibration prompts the best shared setting saved only 18 out of 17,570 fills across the two modes. The release retains the existing adaptive scoring rule. [Eviction sweep](../data/amd-large-cache-eviction.csv)

Next we replayed prefill and decode with capacities from 96 through 196 in increments of four. The [fitting script](../../../tools/fit_cache.py) uses the primes, receiving log, Rust code, JSON and English explanation prompts with and without drafting. It minimizes total decode misses at a fixed 5,720-slot budget. For each candidate it averages the miss count with its two neighbors using weights 1, 2, 1. A penalty of squared slot movement divided by 128 limits changes based on a small sample. Held-out prompts are excluded from the objective.

## Reproduction

Use an idle GPU, the installed Qwen4 and DFlash 2 checkpoints, and new result filenames. The trace and paired tests each load one full model. Run them sequentially. The fitting and validation scripts use the Python standard library.

```powershell
$env:MOE_CASE = "primes,log,code,json,explain,zh,python,zh_math"
$env:MOE_DECODE_TRACE = "artifacts/results/large-new.jsonl"
$env:MOE_CURVE_FILE = "artifacts/results/curves-new.csv"
$env:MOE_LAYOUT_TRIALS = "artifacts/results/pairs-new.jsonl"
$env:MOE_ROUNDS = "4"
cargo test --release --offline --locked --lib trace_decode_cache -- --ignored --nocapture --test-threads=1
cargo test --release --offline --locked --lib replay_decode_layout -- --ignored --nocapture --test-threads=1
python tools/fit_cache.py $env:MOE_CURVE_FILE
cargo test --release --offline --locked --lib compare_decode_layout -- --ignored --nocapture --test-threads=1
python tools/summarize_layout.py $env:MOE_LAYOUT_TRIALS $env:MOE_CURVE_FILE --rounds 4
```

For the eviction sweep run the ignored `replay_decode_cache` test against the same trace and group the five calibration cases. The columns in the sweep CSV give the decay shift (multiply by 1 − 2⁻ˢ), initial prompt multiplier in eighths, and two right shifts applied to rejected rows and to ranks five through eight. All these experiments use synthetic prompts.
