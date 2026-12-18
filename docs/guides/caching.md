# Expert placement and memory budgets

[Documentation](../README.md) · [Serving settings](serving.md) · [GPU routing](gpu-routing.md) · [GPU kernels](kernels.md)

Three settings control different parts of the MoE cache. `--slots` sets the capacity, `--cache-layout` distributes it across layers and `--cache-policy` decides which experts to evict. The defaults are adaptive sizing, uniform layout and least recently used (LRU) eviction.

## Adaptive expert residency

Add `--cache-policy adaptive` to `native` or `console --native` to keep frequently selected experts in the existing VRAM slots. The default remains `lru`. Both policies work with CPU routing, GPU routing and mixed routing. The cache is local to each layer and its size is still set by `--slots`.

In the native console, **Chat → Settings → Adaptive expert cache** selects the policy for the next message. The request inspector shows the selected policy, decode misses and bytes transferred during decode. The overview displays the decode hit rate separately from totals that include prefill. Native API jobs accept `"cache_policy": "adaptive"` or `"cache_policy": "lru"`. Changing policy retains physical slots and resets frequency scores.

## Layer-specific expert cache sizes

`--cache-layout uniform` is the default and gives each layer 8–256 slots. With `--cache-layout profiled`, choose an average of 64–256 slots. At an average of 64, the profile assigns 44–104 slots per layer and 2,560 slots overall (3.05 GiB on Qwen4). The allocation is unchanged through 96. Larger budgets interpolate toward a second profile at 143 and then full residency at 256. Both layouts work with either eviction policy.

Use `--cache-layout resident` or **Load model → Expert storage → Resident** to concentrate a fixed number of slots on whole layers. Every 16 average slots above 64 fully funds another busy layer, up to four selected layers. Layers with all 256 experts and GPU routing need no duplicate host bank, saving 252–312 MiB each, depending on the down projection. The remaining layers get fewer slots. At automatic sizing, full banks can be released once the budget is known. The original GGUF files and quantization are unchanged.

The native console shows the total occupied slots and capacity. Hover over a layer in **Expert routing** to see its own occupancy and upload count. The API exposes the selected `cache_layout` and each layer's `capacity`. With the profiled layout, `slots` is the average.

## Adaptive VRAM and bounded host caching

The CLI and native console default to `--slots adaptive`. The planner evaluates the actual layer sizes for each candidate, including its largest individual binding. Set `--slots 64` to reproduce a fixed allocation. The default reserve is one eighth of the local heap in whole MiB, bounded to 512–4,096 MiB. Override it with `--vram-reserve-mib`. The engine checks for pressure before a new request or an idle batch. Growth requires eight consecutive readings with at least 512 MiB of surplus. It can reclaim capacity down to the layout floor and restore up to the successful startup allocation. Fully resident layers keep their slots. Without Vulkan budget readings the implicit reserve falls back to the minimum layout and reports the missing readings.

`--expert-host-mib N` caps the combined payload of packed expert banks and the stream cache. Whole banks let the GPU route and fill its own slots. Remaining layers use host scheduling and a bounded RAM cache, with the original GGUF files as backing. Set zero for direct file-backed staging. Omit the option to keep all requested banks. The cap excludes OS file caching, temporary buffers, KV and other process memory. On GPUs without suitable mapped storage bindings, use bounded host storage with automatic prompt routing and separate transfers.

```powershell
cargo run --release --locked -- console --native --slots adaptive --cache-layout resident --cache-policy adaptive --gpu-route-layers 40 --expert-host-mib 11392 --port 8759
```

Use `--cache-layout tiered` with `--expert-host-mib` and `--gpu-route-layers` to reduce CPU routing when RAM cannot hold a full set of expert banks. For example, `--slots 104 --cache-layout tiered --expert-host-mib 11080 --gpu-route-layers 40` keeps five complete layers in VRAM and fits the other 35 banks in RAM. The planner preserves the total slot count and at least half of each donor layer's capacity above its minimum profile. Without a RAM limit it uses the profiled layout. See the [Radeon configuration](../benchmarks/rx-9070-xt.md#configuration) for an adaptive example.

The RAM limit above is an example. The console offers **Expert VRAM budget**, **VRAM reserve** and **Expert RAM limit** before loading. Check current slots, released and restored capacity, RAM hits and GGUF reads in the hardware panel or `native.cache_runtime` on `/api/state`.

## Moving expert weights

The [staging code](../../src/qwen/staging.rs) uses wgpu and Rayon. The three GGUF tensors for an expert are packed into a single slot without requantization. The code follows the same steps on AMD and NVIDIA.

The loader derives the size of each slot from that layer’s gate, up and down tensors. Two Q2_K projections and one down projection each contain 4,096 blocks. The shader reads the stride from the dispatch parameters. Host banks, staging transfers, VRAM pools, miss counters and elastic resizing use the same layout.

| Down projection | Bytes per slot | Host bank for 256 experts |
| --- | ---: | ---: |
| Q2_K | 1,032,192 | 252 MiB |
| Q3_K | 1,138,688 | 278 MiB |
| Q4_K | 1,277,952 | 312 MiB |

At 64 uniform slots per layer, Qwen3.5 and Qwen3.6 each allocate 2,650 MiB across 40 layers. Qwen4 allocates 3,120 MiB. These figures cover expert payloads alone. Equal slot counts can have different byte costs, including when redistributing slots with a profiled layout.

- **During loading**, a full layer in VRAM and an immutable host bank use the same upload pipeline. Each chunk holds eight experts (up to 9.75 MiB). The CPU packs the next chunk while the preceding copy can run. The loader waits for the older submission before reusing that space. This limits outstanding expert data to 19.5 MiB. The host bank itself still counts against the RAM budget.
- **During inference**, the cache picks all slots for one wave of experts before the host reorders copies. RAM hits and newly admitted entries are copied immediately. A wave with at least four remaining file reads groups adjacent destination slots, splits runs at eight experts and fills disjoint slices in parallel. Smaller transfers run serially. The next wave can reuse slots only after the current commands have been submitted.
- **During prompt packing**, the CPU gathers token embeddings and hashed per-layer rows in parallel for batches of at least 64 tokens. Short batches keep the serial gather. Both paths use the same row layout.

In `native --profile`, `upload_calls` counts explicit expert copies. A single call can fill several slots. `uploaded_bytes` counts the actual expert payload including GPU fills. Use both counters to distinguish command overhead from transfer volume. Stage times can overlap.

Run the [transfer replay](../../tests/transfer_replay.rs) after a standard 25K lookup. It keeps both models loaded and their expert caches warm. Prompt prefix reuse is disabled. The first request uses DFlash, then two greedy and DFlash pairs run in opposite orders. The test prints prefill, staging, embedding, transfer and token statistics. It checks the lookup code separately from exact agreement on the explanation.

```sh
python tools/bench_cold.py --native target/release/portable-moe --out artifacts/results/transfer-check \
  --engines native dflash --cases 25k --slots 80 --host-mib 4096 --kernel matrix-all --kv f16 --draft-vocab reduced
MOE_25K_MESSAGES=artifacts/results/transfer-check/25k.messages.json \
  cargo test --release --locked --test transfer_replay -- --ignored --nocapture --test-threads=1
```

In PowerShell set `$env:MOE_25K_MESSAGES = "artifacts/results/transfer-check/25k.messages.json"` before the same Cargo command. Use the [kernel tests](kernels.md#verify-cooperative-matrix-support) to check copy contents without timing an entire request.

## Automatic VRAM budgeting

Use `--slots auto` with `native` or `console --native` to size the expert cache at each model load. The following configuration uses the local Q2_K shards and DFlash 2 checkpoint. It requires the optional GPU routing and matrix features described in [GPU routing](#optional-gpu-routing) and [kernel support](kernels.md). In Chat settings select **DFlash 2 → 7** for the speculative benchmark mode. Greedy remains the chat default.

```powershell
cargo run --release --locked -- console --native --slots auto --vram-reserve-mib 1024 --cache-layout profiled --cache-policy adaptive --gpu-route-layers 40 --prefill-kernel f16 --expert-kernel matrix --verify-window adaptive --port 8759
```

The engine queries the active Vulkan adapter after loading the fixed weights, working buffers, optional drafter and routing banks. It leaves a configurable reserve (default 1,024 MiB, minimum 512 MiB) plus 128 MiB of planning margin. It clears the candidate buffers and checks the reserve again. Low headroom or a failed pool allocation causes a smaller retry. Strict `--slots auto` mode requires `VK_EXT_memory_budget` and, on Windows, the matching GPU's dedicated memory counter. If counters are missing or fewer than 64 slots per layer would fit, it reports an error. Fixed numeric sizes remain available without these probes. Omit `--vram-reserve-mib` for fixed sizes.

**Expert cache** shows the chosen pool size, headroom at load and any retries. The CLI JSON includes `cache_plan` and the console exposes `native.cache_plan` at `/api/state`. This is a startup estimate. With `--slots auto`, unload and reload to resize. Use `--slots adaptive` for automatic adjustments between requests.

## Optional GPU routing

Add `--gpu-route-layers N` to `native` or `console --native` to move expert selection and cache fills to the GPU for the first N layers during eligible prompt chunks, greedy decoding and speculative verification. The default is 0. Each enabled layer with a partial cache needs a 252–312 MiB host-visible buffer. On Qwen4 all 40 layers need another 12.19 GiB of addressable memory plus temporary space during loading. Start with a few layers when RAM is limited. The device must support mappable storage and a binding large enough for the layer’s bank. Leave `CUBECL_WGPU_DEFAULT_DEVICE` unset for this mode.

```powershell
cargo run --release --locked -- native --gpu-route-layers 4 --profile --tokens 8
cargo run --release --locked -- console --native --dflash --gpu-route-layers 40 --cache-policy adaptive --cache-layout profiled --prefill-kernel f16 --prefill-routing auto --port 8754
```

With all 40 layers enabled, [greedy decoding](gpu-routing.md) and [speculative verification](gpu-routing.md#decode-and-verification) return predictions and cache assignments together once per target batch. The console reports GPU verification batches, rows and decode routing waits. A batch counts once even when only some layers use GPU routing. Enable profiling for separate prefill and output waits.

Each verification row selects eight experts. The default uniform cache covers the last committed token and up to seven proposals from DFlash 2 or prompt lookup. Smaller uniform caches use CPU routing for windows that exceed the limit. The profiled layout handles these windows in up to two GPU waves on smaller layers. Replay without predictions uses CPU routing.

Use `--prefill-routing auto|cpu|gpu` to choose how multi-token prompt chunks are scheduled. This setting operates independently of DFlash 2 and the dense prefill kernel.

| Policy | Prompt behavior |
| --- | --- |
| `auto` (default) | Route 9–63 tokens on the enabled GPU layers. With matrix experts, route 512 or more when all 40 layers have GPU routing or the tiered plan permits it. For 64–511 tokens, use the matrix planner only when all 40 layers stay in VRAM and use GPU routing. All cases require at least 64 slots per layer on average. |
| `cpu` | Keep multi-token prompt scheduling on the CPU, even with packed banks. |
| `gpu` | Route every chunk of at least 9 tokens on the enabled GPU layers. Requires packed banks and at least 64 slots per layer on average. Matrix experts use the grouped GPU planner for 64 or more rows. Rounding differences can change an answer. |

For grouped [matrix experts](kernels.md#cooperative-matrices-for-routed-experts), the GPU schedules the weight copies and matrix groups directly, and Rust verifies every cache assignment at the end of the chunk. **Requests** reports prompt routing waits separately from GPU progress checks. Prompt prefix reuse can reduce the size of the chunk that actually runs.

The prompt scheduler groups assignments into up to seven waves at 64 slots or eleven at 44 slots and returns the expert IDs and slots once per chunk. It reuses existing weight buffers. For chunks of at least 128 tokens it submits work in groups of eight GPU-routed layers. With all 40 layers resident and GPU-routed, two groups can be in flight. Other layouts wait for each group. **Requests → Profile** shows these waits separately.

## Experimental CPU and GPU expert execution

`native --cpu-expert-layers N` lets the last N layers compute selected cold experts on CPU during decode. The default is 0 and the maximum is 40. Prompt scheduling is unchanged. The native console exposes **Chat → Settings → CPU experts** for the next message. The corresponding `POST /api/runs` field is `"cpu_expert_layers": 4`. Changing N clears the saved conversation prefix.

CPU execution trades GPU transfers for host computation and synchronization. Leave it off initially. Measure wall time and tokens per second along with transfer volume.
