# Qwen4 benchmarks

[Documentation](../README.md) · [Engine design and Basalt comparison](../guides/basalt-comparison.md)

Each report compares single-GPU configurations on one machine with thinking disabled and no prompt reuse. The workloads and timers differ between platforms. Compare engines within a report.

| Platform | What the test measures | Reference engines | Data |
| --- | --- | --- | --- |
| [RX 9070 XT · Windows](rx-9070-xt.md) | Warmed engine time for an inventory lookup and a short list of primes. Median over repeated requests. | Strata HIP, llama.cpp Vulkan | [36 requests](data/rx-9070-xt.csv) |
| [RTX 5090 · Linux](rtx-5090.md) | First and last visible tokens after model loading. One request each for chat, JSON, prose and four lookups up to 200K. | llama.cpp Vulkan and CUDA, Basalt CUDA | [35 requests](data/rtx-5090.csv) |

## Read the results

- **Prefill** measures processing the prompt. For long documents, time to first token often dominates.
- **Decode** measures generation. A drafter can speed up predictable output when the target accepts many proposals.
- **Time to answer** includes both phases. Check the output lengths and task results alongside speed. Different engines can produce different answers.

## Run a comparison

Use the [Windows setup](../guides/measurements.md) and [Radeon runner](rx-9070-xt.md#reproduce) for warmed requests, or the [first-request protocol](cold.md) and [GeForce runner](rtx-5090.md#reproduce) for latency and retrieval. For individual shader timings, see [kernel profiling](../guides/kernels.md#profiling).

Keep raw output under `artifacts/results/`. Each published CSV contains the complete set of timed requests for the listed configurations, including failed checks. Verify prompt identity, answer checks, output lengths, cache use and timings before replacing a report.

## DeepSeek on the RX 9070 XT

The [DeepSeek-V4.1-Flash report](../guides/deepseek.md#incremental-results) measures five predictions on a sliced checkpoint and checks the results against the Rust CPU decoder. It compares four trials per build with the same adaptive memory budget. Process time includes startup and trace capture. Decode throughput covers only the four feedback steps in each trial. The report includes mapped readbacks, expert reuse and weight transfer volume.
