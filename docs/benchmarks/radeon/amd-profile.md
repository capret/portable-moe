# Where the Qwen4 prefill gains came from

On the Radeon RX 9070 XT, the main gain in this experiment came from doing more work per weight upload. The tests used the same Q2_K checkpoint, 64 resident experts per layer, and portable WGSL shaders. Each optimized run returned the same token IDs as the control. These results isolate improvements in this project. They cannot establish how much of Basalt's performance depends on NVIDIA-specific code.

## One change at a time

Each row adds a change to the previous row. We measured a 614-token prompt with a 32-token output limit and GPU timestamps enabled. The file cache and shaders were warm. We cleared expert residency before each run. GB uses decimal units.

| Cumulative configuration | Prefill tokens/s | Routing waits | Expert GB uploaded during prefill | Host upload preparation |
| --- | ---: | ---: | ---: | ---: |
| 8 tokens, scalar projections, CPU selection | 47.1 | 3,080 | 42.64 | 5,877 ms |
| Group expert uses, 192-token batches | 104.2 | 160 | 16.70 | 2,511 ms |
| Share projection weights across four tokens | 120.4 | 160 | 16.70 | 2,524 ms |
| Select output tokens on the GPU | 120.7 | 160 | 16.70 | 2,506 ms |
| Fit the entire prompt in one batch | 187.5 | 40 | 9.02 | 1,147 ms |
| Reuse upload buffers across layers | 284.6 | 40 | 9.02 | 365 ms |

The last step reduced upload preparation while transferring the same number of expert bytes. Moving token selection onto the GPU cut decode readback from 32.06 MB to 1.27 MB in the diagnostic run. The remaining readback carries routing scores. Decode throughput barely changed with GPU selection alone. Each row is one diagnostic run, so small differences are inconclusive. Stage records

## Repeated runs with profiling off

On the same prompt with a 256-token limit, median time to process the prompt fell from 13.81 s to 2.19 s. Both native paths produced the same 110 output tokens and stopped. The separately warmed llama.cpp server produced a different continuation with 140 reported predictions. It processed the prompt in 1.14 s. Model placement, context allocation, end-token accounting and file caching affect comparisons across engines.

The [README](../../guides/measurements.md#paired-measurements-on-the-radeon-rx-9070-xt) includes the three-run medians and reproduction commands. To reproduce the table above, choose a fresh output file and set the environment variables before running the benchmark.

```powershell
$env:MOE_REFERENCE_MIXERS = "1"
$env:MOE_CASE = "log"
$env:MOE_MAX_TOKENS = "32"
$env:MOE_ROUNDS = "1"
$env:MOE_PROFILE = "1"
$env:MOE_VARIANTS = "baseline,grouped,tiled,gpu_selection,wide,optimized"
$env:MOE_BENCH_FILE = "artifacts/stages.jsonl"
cargo test --release --locked --lib compare_variants -- --ignored --nocapture
```

## Remaining limits

A single sequence needs one new token at a time during ordinary decode. The original optimized path waits on 40 routing decisions per step. The [GPU routing experiment](../../guides/gpu-routing.md) removes those waits for single-token decode. Increasing the prefill batch cannot eliminate those waits. An early experiment that unrolled the entire recurrent loop changed token IDs on the log prompt and was discarded. The [newer kernels](amd-kernels.md) retain the scalar state update. No AMD-specific kernel was added.
