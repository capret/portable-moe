# Expert placement and memory budgets

[Documentation](../README.md) / [Project](../../README.md)

## Adaptive expert residency

Add `--cache-policy adaptive` to `native` or `console --native` to keep frequently selected experts in the existing VRAM slots. The default remains `lru`. Both policies work with CPU routing, GPU routing and mixed routing. The cache is local to each layer and its size is still set by `--slots`.

In the native console, **Chat → Settings → Adaptive expert cache** selects the policy for the next message. The request inspector shows the selected policy, decode misses and bytes transferred during decode. The overview displays the decode hit rate separately from totals that include prefill. Native API jobs accept `"cache_policy": "adaptive"` or `"cache_policy": "lru"`. Changing policy retains physical slots and resets frequency scores.

On the 614-token receiving log with all 40 GPU routing layers, adaptive residency reduced decode expert traffic from 8.45 to 7.67 GB with the same 64 slots per layer. Throughput differences were small. [Measurements and reproduction](../benchmarks/radeon/amd-residency.md)

## Layer-specific expert cache sizes

`--cache-layout uniform` is the default and gives each layer 8–256 slots. With `--cache-layout profiled`, choose an average of 64–256 slots. At the default of 64, the original profile assigns 44–104 slots per layer and 2,560 slots overall (3.05 GiB). The allocation is unchanged through 96. Larger budgets interpolate toward a second profile at 143 and then full residency at 256. Both layouts work with either eviction policy.

The [larger cache profile](../benchmarks/radeon/amd-large-cache.md) redistributes 254 of 5,720 slots at an average of 143. On eight Qwen4 prompts it reduced decode weight transfers by 2.10% for DFlash 2 and 2.27% for greedy decoding at the same memory budget. Individual prompts can require more transfers.

Use `--cache-layout resident` or **Load model → Expert storage → Resident** to concentrate a fixed GPU budget on whole layers. Every 16 average slots above 64 fully funds another busy layer, up to four selected layers. Layers with all 256 experts and GPU routing need no duplicate host bank, saving 312 MiB each. The remaining layers get fewer slots. At automatic sizing, full banks can be released once the budget is known. The original GGUF files and quantization are unchanged. [Radeon replay and benchmark results](../benchmarks/radeon/amd-resident.md)

The native console shows the total occupied slots and capacity. Hover over a layer in **Expert routing** to see its own occupancy and upload count. The API exposes the selected `cache_layout` and each layer's `capacity`. With the profiled layout, `slots` is the average. [Measurements, calibration and limitations](../benchmarks/radeon/amd-cache-layout.md)

## Adaptive VRAM and bounded host caching

Use `--slots adaptive` for the device-scaled reserve and idle memory checks. The default reserve is one eighth of the local heap in whole MiB, bounded to 512–4,096 MiB. Override it with `--vram-reserve-mib`. The engine checks for pressure before a new request or an idle batch. Growth requires eight consecutive readings with at least 512 MiB of surplus. It can reclaim capacity down to the layout floor and restore up to the successful startup allocation. Fully resident layers keep their slots. Without Vulkan budget readings the implicit reserve falls back to the minimum layout and reports the missing readings.

`--expert-host-mib N` caps the combined payload of packed expert banks and the stream cache. Whole banks let the GPU route and fill its own slots. Remaining layers use host scheduling and a bounded RAM cache, with the original GGUF files as backing. Set zero for direct file-backed staging. Omit the option to keep all requested banks. The cap excludes OS file caching, temporary buffers, KV and other process memory. On GPUs without suitable mapped storage bindings, use bounded host storage with automatic prompt routing and separate transfers.

```powershell
cargo run --release --locked -- console --native --slots adaptive --cache-layout resident --cache-policy adaptive --gpu-route-layers 40 --expert-host-mib 11392 --port 8759
```

Use `--cache-layout tiered` with `--expert-host-mib` and `--gpu-route-layers` to reduce CPU routing when RAM cannot hold a full set of expert banks. For example, `--slots 104 --cache-layout tiered --expert-host-mib 11080 --gpu-route-layers 40` keeps five complete layers in VRAM and fits the other 35 banks in RAM. The planner preserves the total slot count and at least half of each donor layer's capacity above its minimum profile. Without a RAM limit it uses the profiled layout. [Placement and Radeon results](../benchmarks/radeon/amd-tiered.md)

The RAM limit above is an example. The console offers **Expert VRAM budget**, **VRAM reserve** and **Expert RAM limit** before loading. Check current slots, released and restored capacity, RAM hits and GGUF reads in the hardware panel or `native.cache_runtime` on `/api/state`. [Radeon measurements and validation](../benchmarks/radeon/amd-adaptive.md)

## Automatic VRAM budgeting

Use `--slots auto` with `native` or `console --native` to size the expert cache at each model load. The following configuration uses the local Q2_K shards and DFlash 2 checkpoint. It requires the optional GPU routing and matrix features described above and below. In Chat settings select **DFlash 2 → 7** for the speculative benchmark mode. Greedy remains the chat default.

```powershell
cargo run --release --locked -- console --native --slots auto --vram-reserve-mib 1024 --cache-layout profiled --cache-policy adaptive --gpu-route-layers 40 --prefill-kernel f16 --expert-kernel matrix --verify-window adaptive --port 8759
```

The engine queries the active Vulkan adapter after loading the fixed weights, working buffers, optional drafter and routing banks. It leaves a configurable reserve (default 1,024 MiB, minimum 512 MiB) plus 128 MiB of planning margin. It clears the candidate buffers and checks the reserve again. Low headroom or a failed pool allocation causes a smaller retry. Automatic sizing requires `VK_EXT_memory_budget` and, on Windows, the matching GPU's dedicated memory counter. If counters are missing or fewer than 64 slots per layer would fit, it reports an error. Fixed numeric sizes remain available without these probes. Omit `--vram-reserve-mib` for fixed sizes.

**Expert cache** shows the chosen pool size, headroom at load and any retries. The CLI JSON includes `cache_plan` and the console exposes `native.cache_plan` at `/api/state`. This is a startup estimate. With `--slots auto`, unload and reload to resize. Use `--slots adaptive` for automatic adjustments between requests. [Radeon results and reproduction](../benchmarks/radeon/amd-cache-budget.md)

## Optional GPU routing

Add `--gpu-route-layers N` to `native` or `console --native` to move expert selection and cache fills to the GPU for the first N layers during eligible prompt chunks, greedy decoding and speculative verification. The default is 0. Each enabled layer with a partial cache needs a 312 MiB host-visible buffer. All 40 layers need another 12.19 GiB of addressable memory plus temporary space during loading. Start with a few layers when RAM is limited. The device must support mappable storage and a 312 MiB binding. Leave `CUBECL_WGPU_DEFAULT_DEVICE` unset for this mode.

```powershell
cargo run --release --locked -- native --gpu-route-layers 4 --profile --tokens 8
cargo run --release --locked -- console --native --dflash --gpu-route-layers 40 --cache-policy adaptive --cache-layout profiled --prefill-kernel f16 --prefill-routing auto --port 8754
```

With all 40 layers enabled, [greedy decoding](gpu-routing.md) and [speculative verification](../benchmarks/radeon/amd-verify-routing.md) return predictions and cache assignments together once per target batch. The console reports GPU verification batches, rows and decode routing waits. A batch counts once even when only some layers use GPU routing. Enable profiling for separate prefill and output waits.

Each verification row selects eight experts. The default uniform cache covers the last committed token and up to seven proposals from DFlash 2 or prompt lookup. Smaller uniform caches use CPU routing for windows that exceed the limit. The profiled layout handles these windows in up to two GPU waves on smaller layers. Replay without predictions uses CPU routing.

Use `--prefill-routing auto|cpu|gpu` to choose how multi-token prompt chunks are scheduled. This setting operates independently of DFlash 2 and the dense prefill kernel.

| Policy | Prompt behavior |
| --- | --- |
| `auto` (default) | Use GPU routing on enabled layers for chunks of 9–63 tokens. Also route chunks of 512 or more on the GPU when all 40 layers have packed banks and matrix experts are enabled. Both cases require at least 64 slots per layer on average. |
| `cpu` | Keep multi-token prompt scheduling on the CPU, even with packed banks. |
| `gpu` | Route every chunk of at least 9 tokens on the enabled GPU layers. Requires packed banks and at least 64 slots per layer on average. Matrix experts use the grouped GPU planner for 64 or more rows. Rounding differences can change an answer. |

The [grouped GPU routing benchmark](../benchmarks/radeon/amd-matrix-routing.md) compares the same grouped matrix kernels with host and GPU planning. The GPU schedules the weight copies and matrix groups directly, and Rust verifies every cache assignment at the end of the chunk. **Requests** reports prompt routing waits separately from GPU progress checks. Prompt prefix reuse can reduce the size of the chunk that actually runs.

The [Radeon prefill comparison](../benchmarks/radeon/amd-prompt-routing.md) covers empty and warm expert caches. The prompt scheduler groups assignments into up to seven waves at 64 slots or eleven at 44 slots and returns the expert IDs and slots once per chunk. It reuses existing weight buffers. Long GPU-routed chunks also synchronize after groups of eight layers for cancellation and progress. Requests → Profile shows these waits separately.

## Experimental CPU and GPU expert execution

`native --cpu-expert-layers N` lets the last N layers compute selected cold experts on CPU during decode. The default is 0 and the maximum is 40. Prompt scheduling is unchanged. The native console exposes **Chat → Settings → CPU experts** for the next message. The corresponding `POST /api/runs` field is `"cpu_expert_layers": 4`. Changing N clears the saved conversation prefix.

**Keep the default for speed on the RX 9070 XT.** With DFlash 2 Auto on four workloads, enabling all 40 layers cut expert weight uploads by 46.8% and reduced pooled decode throughput from 82.06 to 62.03 tokens/s. [Hybrid benchmark, counters and reproduction](../benchmarks/radeon/amd-hybrid.md)
