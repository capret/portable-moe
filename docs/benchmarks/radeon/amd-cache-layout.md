# Layer-specific expert cache sizes on AMD

This report covers the original 64-slot profile. See [large-cache measurements](amd-large-cache.md) for the second calibration point at 143 slots per layer on average.

**The profiled layout reduced decode weight transfers by 3.58–4.15% across this prompt mix.** Throughput changed by −0.35% to +1.26%. These timing differences are small enough that repeating the experiment under different system load could change their sign. The default remains uniform. Use the profiled layout when reducing transfers is the priority and check it against your workload.

## Results

Windows, Radeon RX 9070 XT, Vulkan via wgpu, native Qwen4-35B-A3B Q2_K, RadixArk DFlash 2, 40 GPU routing layers, adaptive eviction, automatic prompt routing and FP16 tiled prefill. Both configurations allocate exactly **3,271,557,120 bytes** for packed expert pools. GPU activation buffers, persistent weights and host-visible expert banks are separate.

Each pair compares 18 timed requests per layout, three for each prompt. GB uses decimal units. The change columns use the uniform layout as the baseline. Pooled decode rates divide 2,403 advances by total decode time. The first token belongs to prefill. An EOS decision counts as an advance.

| Mode | Uniform GB | Profiled GB | Transfer change | Uniform tok/s | Profiled tok/s | Rate change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 109.36 | 105.01 | -3.97% | 63.07 | 63.61 | 0.86% |
| Fixed 7 | 177.90 | 170.51 | -4.15% | 75.69 | 75.42 | -0.35% |
| Auto | 125.92 | 121.42 | -3.58% | 86.98 | 88.07 | 1.26% |

These bytes count cache misses multiplied by the packed expert size of 1,277,952 bytes. The benchmark checks each count against GPU fills. This measures the expert payload requested by the engine. PCIe traffic, transfer overhead, command buffers and dense model weights are outside the count. Including prefill, Auto expert loads fell from 176,851 to 173,326, a 1.99% reduction. Initial prefill loads were unchanged on these cold-cache requests.

### Differences by prompt

Negative percentages mean fewer expert bytes transferred during decode. Each rate pair gives median Auto tokens/s for uniform / profiled layouts.

| Prompt | Greedy bytes | Fixed 7 bytes | Auto bytes | Auto tok/s |
| --- | ---: | ---: | ---: | ---: |
| Prime list | 1.45% | 2.04% | 1.41% | 148.05 / 147.41 |
| Receiving log | -3.55% | -3.53% | -3.39% | 62.67 / 63.73 |
| Rust code | -4.16% | -3.50% | -3.91% | 119.73 / 119.38 |
| Story | -8.31% | -7.36% | -7.95% | 62.54 / 62.85 |
| JSON squares | 0.24% | 2.51% | 2.09% | 181.61 / 179.61 |
| Sunset explanation | -7.72% | -7.18% | -7.55% | 58.13 / 62.14 |

The first four prompts were used to calibrate slot sizes. JSON and the sunset explanation were held out of that calculation. Together the two held-out prompts saved 2.30% of greedy, 2.46% of fixed and 1.26% of Auto decode transfers. The JSON regression illustrates the cost of a fixed layout. A short or specialized prompt can favor a layer whose pool shrank.

All 144 generations, including warm-ups, matched the uniform greedy token IDs and stop condition for the corresponding prompt. The fixed modes also agreed on proposals, accepted tokens, recurrent repairs, target rows and target batches. Auto adapts to measured latency and can change its decisions. No run had a per-layer decode routing readback. The target still returns one result per decode batch.

The [trial CSV](../data/amd-cache-layout-trials.csv) includes every run. The [per-layer CSV](../data/amd-cache-layout-layers.csv) sums prefill and decode misses over the 54 measured requests per layout, across all three modes. Layer 0 increased from 64 to 104 slots and required 11,860 fewer loads. Other layers gave up slots to fund that increase.

## How it works

The [layout](../../../src/qwen4/layout.rs) redistributes 152 of 2,560 slots. Ten layers give up capacity, nine receive more and the remaining 21 stay at 64. Pool sizes are fixed at model load, between 44 and 104 slots. The eviction policy still decides which experts occupy each pool. No per-user data is collected to update the allocation.

[Calibration](../../../src/qwen4/bench.rs) replays four synthetic greedy traces using adaptive eviction. For each layer, it simulates capacities from 44 through 104 in steps of four. Dynamic programming minimizes the sum of simulated decode misses with a fixed 2,560-slot budget. The objective adds a tuning penalty of 30 per layer below 64 slots to limit extra planning in speculative verification. This penalty is a heuristic. The original calibration traces used standard prefill, so actual FP16 runs can have different miss counts.

A full verification batch can select 64 distinct experts. When a layer has fewer slots than the number of assignments, the [GPU scheduler](../../../src/qwen4/kernels/prompt_route.wgsl) groups repeated assignments and issues up to two waves, using verification probabilities and decode cache scores. The smallest pool allows at least 44 experts in the first wave and 22 in the next. The GPU keeps intermediate jobs on the device. Rust verifies assignments against its own cache at output readback. Larger prompt batches may take up to eleven waves per layer.

## Reproduction

Follow the [project setup](../../guides/native.md) and unload other models. The benchmark uses a separate physical model load for each layout, uniform first. This order avoids extra weight buffers but can introduce timing drift. Each prompt has one warm-up round per mode, then three measured rounds with the mode order rotated. Logical residency is reset before each request. No prefix reuse or profiling is enabled. Use a fresh file name.

```powershell
New-Item -ItemType Directory -Force -Path artifacts/results | Out-Null
$env:MOE_LAYOUT_FILE = 'artifacts/results/layout-reproduction.jsonl'
$env:MOE_ROUNDS = '3'
cargo test --release --offline --locked --lib compare_layouts -- --ignored --nocapture
Remove-Item Env:MOE_LAYOUT_FILE, Env:MOE_ROUNDS
```

To recompute the allocation from synthetic traces, run the commands below. Set `MOE_ASSERT_LAYOUT=1` to assert an exact match with the compiled allocation when replaying the original calibration file. New traces can differ with the backend or checkpoint.

```powershell
$env:MOE_TRACE_FILE = 'artifacts/results/layout-trace-reproduction.jsonl'
cargo test --release --offline --locked --lib trace_residency -- --ignored --nocapture
$env:MOE_CAPACITY_TRACE = $env:MOE_TRACE_FILE
cargo test --release --offline --locked --lib replay_capacity -- --ignored --nocapture
Remove-Item Env:MOE_TRACE_FILE, Env:MOE_CAPACITY_TRACE
```

Select `--cache-layout profiled --slots 64` with either `native` or `console --native`. Omit the layout flag or choose `uniform` to restore equal capacities. The CLI reports the entire array in `layer_capacities`. The console API reports each capacity in `native.layers`. Hover a layer in **Expert routing** to inspect its occupancy.
