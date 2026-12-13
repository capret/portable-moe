# Qwen4 comparison on the Radeon RX 9070 XT

The [benchmark client](../../../tools/bench_reference.py) supports portable-moe, llama.cpp and [Niko1221/Strata](https://github.com/Niko1221/Strata). Each server runs alone on localhost. All three used the local ggml-org Qwen4-35B-A3B Q2_K checkpoint. The Strata runs used a locally prepared copy on 13 December 2026. [All 30 timed requests](../data/amd-qwen4-engines.csv) passed the basic answer checks.

## Results to date

The native rows below are the original three-engine comparison. The [newer expert kernel results](amd-expert-pipeline.md) use 5,720 expert slots and a different native build. They do not replace the 2,560-slot measurements here.

Windows, Radeon RX 9070 XT 16 GB, single request at a time. Medians of three measured requests per workload after one warm-up. The receiving log asks for the mass in bin 17. Each answer passed the check for 119 grams or the eight primes in order. The checks cover the requested facts only.

| Engine and draft mode | Primes prefill | Primes decode | Log prefill | Log decode | Log output tokens | Log engine seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| llama.cpp Vulkan, off, earlier run | 109.53 | 29.52 | 539.56 | 28.35 | 140 | 6.073 |
| portable-moe Vulkan, off | 292.01 | 72.86 | 624.31 | 70.64 | 112 | 2.568 |
| portable-moe Vulkan, DFlash 2 up to 7 | 286.22 | 174.09 | 619.22 | 83.75 | 112 | 2.329 |
| Strata HIP, off, automatic cache (6,669 slots) | 190.30 | 84.00 | 1,510.80 | 90.20 | 110–122 | 1.640 |
| Strata HIP, off, 2,560 slots | 148.80 | 77.50 | 726.50 | 72.20 | 98–125 | 2.595 |

Rates are server-reported tokens per second. Engine seconds are the median of prompt plus decode time per request, excluding HTTP and loading. The native console uses Q2_K, 2,048 context, profiled expert pools, adaptive eviction, 40 GPU routing layers, FP16 prefill and matrix prompt experts. DFlash uses full vocabulary and adaptive verification. The [earlier llama.cpp benchmark](../../guides/native.md) used b13171, Q2_K, 4,096 context and automatic placement. The original JSONL lacks launch metadata, so the tool labels those fields unknown. Output lengths and the accounting for the first and stop tokens can differ between engines. Compare both the time to answer and the token rates.

### What changed with the cache

Both Strata runs used HIP engine 0.1.76, Control 0.1.78, one slot, a 2,048-token context, FP16 KV, 1,024-row prefill and 1,024 MiB of VRAM reserve. Each run started a fresh server. Only the requested expert cache size changed. All twelve timed requests reported zero cached prompt tokens and zero speculative tokens. There is no MTP block in this checkpoint. Strata's plain verify window of two remained configured, with no drafter and both lookup mechanisms off.

* **Automatic.** Strata initially estimated 9,043 GPU slots. After testing memory pressure it settled on 6,669 slots (7.94 GiB) with 4.67 GiB of experts in RAM. Its counters showed no expert reads from the file tier during requests.
* **2,560 slots.** This matches the native GPU expert pool size (3.05 GiB). Strata kept 8.02 GiB of experts in host RAM and logged 8,784 file-tier reads by the end of the run, including warm-ups. Windows can serve these reads from its file cache. The count does not measure physical disk traffic.

The receiving log is the clearest signal. Changing Strata's cache setting reduced median log decode from 90.2 to 72.2 tokens/s and prefill from 1,510.8 to 726.5. At equal slot counts, Strata and portable-moe greedy took 2.595 and 2.568 seconds respectively, with different output lengths. Cache size also changed host placement and transfer decisions. This small experiment does not isolate a HIP versus Vulkan effect. The [native cache sweep](amd-cache-budget.md) follows up with larger expert pools and automatic memory budgeting in portable-moe.

### Checkpoint fidelity

The [three-shard adapter](../../../tools/prepare_strata_q2k.py) gives Strata's [splitter](https://github.com/Niko1221/Strata/blob/main/terminal/tools/qwen4_split_gguf.py) metadata from shard one and all 882 tensors from shards two and three. The embedding table stays in shard two. The resulting 1,021 trunk tensors matched all 16,333,410,816 source bytes after row splitting. Strata's packer then reported 80 exact conversions and 122 rounded conversions with `--compat-bf16`. The HIP engine also quantized hyperconnection projections to Q8_0 at load. The routed experts and PLE table kept their original encodings. The three log continuations differed in each Strata run. Sharing a source checkpoint does not imply identical runtime arithmetic or tokens.

## Running a comparison

Start one engine at a time, with one slot, and unload its model before starting another. Use fresh output names. The same two prompts and output caps (40 and 256) apply to all engines. The runner requests temperature zero, thinking off and no prompt reuse. It rejects cached or missing cache counts and missing timings. Strata may tokenize a different number of prompt tokens, which the report shows. Trace files contain the prompts, answers and server timings.

For the [native console](../../guides/native.md#adaptive-verification) and [llama.cpp](../../guides/measurements.md#optional-llamacpp-baseline), run each command while its server is ready.

```powershell
python tools/bench_reference.py --engine native --draft off --port 8758 --build recovery --output artifacts/native-off.jsonl
python tools/bench_reference.py --engine native --draft 7 --port 8758 --build recovery --output artifacts/native-7.jsonl
# After switching to llama.cpp
python tools/bench_reference.py --engine llama.cpp --port 8743 --build b13171 --pack Q2_K --backend Vulkan --context 4096 --output artifacts/llama.jsonl
```

### Strata using local Q2_K weights

This experiment used the [Control 0.1.78 Windows archive](https://github.com/Niko1221/Strata/releases/tag/v0.2.29) in `artifacts/strata` and the [Windows HIP rx9070 Q4 Lite 0.1.76 archive](https://github.com/Niko1221/Strata/releases/tag/v0.2.28) in `artifacts/strata/hip`, verified against the release digest and catalog. The GGUF engine is `hip/strata.exe`. No additional checkpoint or system installation was needed. The original shards must remain in place.

For a fresh setup, run these commands from the repository root once. Allow about 18 GiB of free space beyond the original model. The adapter refuses to overwrite a trunk or config. On this machine these files are already prepared. To recheck just the trunk, run the adapter with `--verify-only`.

```powershell
$py = "artifacts/strata/python/python.exe"
& $py tools/prepare_strata_q2k.py
& $py artifacts/strata/tools/iq_pack.py --gguf artifacts/strata/q2k/trunk40.gguf --out artifacts/strata/q2k/pack --compat-bf16
& $py tools/prepare_strata_q2k.py --config-dir artifacts/strata/q2k
```

Unload other models first. Run the offline server in a dedicated PowerShell window. Use `server.json` for automatic placement, stop the server, then use `limited.json` for 2,560 slots. The actual counts appear in `engine.log` and `limited.log` respectively.

```powershell
$env:STRATA_NO_AUTO_CONVERSATION_CACHE = '1'
$env:STRATA_ENGINE = (Resolve-Path artifacts/strata/hip/strata.exe).Path
$env:PATH = (Resolve-Path artifacts/strata/hip).Path + ';' + $env:PATH
& artifacts/strata/python/python.exe artifacts/strata/serve/server.py --engine strata --config artifacts/strata/q2k/server.json --host 127.0.0.1 --port 8760 --offline --parallel 1 --no-api-key
```

In a second window run the matching benchmark for each server. External options record the running configuration. Only native `--draft` sets drafting on the request. The trial filename distinguishes the two cache sizes.

```powershell
python tools/bench_reference.py --engine strata --port 8760 --pack Q2_K --backend HIP --context 2048 --build 0.1.76 --draft off --output artifacts/strata-auto-cache.jsonl
# After restarting with limited.json
python tools/bench_reference.py --engine strata --port 8760 --pack Q2_K --backend HIP --context 2048 --build 0.1.76 --draft off --output artifacts/strata-2560.jsonl
python tools/compare_engines.py artifacts/llama.jsonl artifacts/native-off.jsonl artifacts/native-7.jsonl artifacts/strata-auto-cache.jsonl artifacts/strata-2560.jsonl
```

The [summary tool](../../../tools/compare_engines.py) checks prompt text, answer, token cap, timing validity, cache use and trial completeness. Avoid pooling results from these two prompts with the [nine-prompt recovery study](amd-recovery.md), which uses different limits and cache resets.

## What we tested from Strata

Strata has [RDNA4-specific kernel selection](https://github.com/Niko1221/Strata/blob/main/engine/src/core/arch_defaults.cpp) and [fused convolution, SiLU and L2 normalization](https://github.com/Niko1221/Strata/blob/main/engine/src/prefill/kernels.cu). The local experiment implements the same idea independently in WGSL. It keeps token order sequential within a head so it can reuse our in-place buffer. Strata's tiled implementation has a different memory layout and parallelism.

GPU microseconds for **one layer's convolution and normalization only**, lower is better. These are local wgpu measurements. All three experimental variants matched every output and history value bit-for-bit.

| Rows | Existing two passes | Fused | Fused with local history | Local history with separate L2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.943 | 2.174 | 1.973 | **1.354** |
| 4 | **3.356** | 4.497 | 6.255 | 3.637 |
| 8 | **5.220** | 7.583 | 11.949 | 6.679 |
| 32 | **14.354** | 22.753 | 39.949 | 21.546 |
| 128 | **54.806** | 88.483 | 157.613 | 84.515 |

[Three process runs](../data/amd-strata-conv.csv), median of each run's median. Each run rotates four variants with four warm-up rounds and twelve measured rounds of 64 repeated GPU passes. Synthetic inputs are reset between rounds. The measurements exclude CPU work and model weights outside the convolution. The [test kernels](../../../src/qwen4/kernels/reference.wgsl) are absent from release builds.

Fusion did not improve this layout. Keeping history local with a separate normalization pass saved 0.589 µs at one token, about 18 µs across the 30 recurrent layers if the saving carried over. A production change would need a full-model test. The stronger next candidate is a **limit on expert replacements per window**, inspired by [Strata's cache controls](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md). Compare replacement costs, upload bytes and throughput together. Our [CPU expert trial](amd-hybrid.md) already showed that fewer transfers can coincide with slower decoding.

```powershell
python -m unittest discover -s tools -p 'test_*.py' -b
cargo test --release --locked --lib compare_conv_l2 -- --ignored --nocapture
```
