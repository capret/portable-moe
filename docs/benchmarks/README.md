# Qwen4 benchmarks

[Documentation](../README.md) · [Engine design and Basalt comparison](../guides/basalt-comparison.md)

Both reports use Qwen4-35B-A3B on one GPU with thinking disabled and no prompt reuse. **Compare engines within a report.** The machines differ in memory placement, workloads, warm-up and timing.

| | [Radeon RX 9070 XT](rx-9070-xt.md) | [GeForce RTX 5090](rtx-5090.md) |
| --- | --- | --- |
| Platform | Windows, 16 GB VRAM | Linux, 32 GB VRAM |
| portable-moe placement | Five complete expert banks on the GPU, 35 in system RAM | All 10,240 routed experts on the GPU |
| Workloads | Inventory lookup, list of primes | Chat, JSON, prose and four lookups from 25K to 200K |
| Measurement | Median engine time after warm-up | First and last visible output, one request per case after loading |
| Reference engines | Strata HIP, llama.cpp Vulkan | llama.cpp Vulkan and CUDA, Basalt CUDA |
| Request data | [36 timed requests](data/rx-9070-xt.csv) | [35 first requests](data/rtx-5090.csv) |
| Reproduction | [Windows setup](../guides/measurements.md) · [Commands](rx-9070-xt.md#reproduce) | [Timing protocol](cold.md) · [Commands](rtx-5090.md#reproduce) |

## Which number matters?

- **Waiting for the answer to start?** Look at time to first token. Long inputs can spend most of their time processing the prompt. The GeForce report measures visible output, including any stream buffering.
- **Reading a streamed response?** Look at decode tokens per second. Predictable output can benefit from [DFlash 2](../guides/native.md#optional-dflash-2-decoding) when many proposed tokens pass verification.
- **Waiting for the whole answer?** Compare time to finish alongside output length and answer checks. On the GeForce JSON task, portable-moe generated 185 tokens in both modes. DFlash 2 reduced time to the last token from 1.501 s to 0.571 s. On prose it rose from 1.387 s to 1.463 s.

## Interpreting comparisons

Portable-moe and llama.cpp use the same Q2_K GGUF files. Strata uses a conversion of those weights. Basalt uses its own NVFP4 pack, chat template and drafter. These comparisons measure complete engine configurations. To isolate the cost of a specific operation in portable-moe, use [kernel profiling](../guides/kernels.md#profiling).

Keep raw logs under `artifacts/results/`. For a published configuration, include every timed request in the platform CSV, even when an answer fails a check. Verify prompt identity, output lengths, cache use, answer checks and timings before replacing a report.
