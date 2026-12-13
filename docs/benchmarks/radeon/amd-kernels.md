# Faster Qwen4 attention and recurrent layers

These measurements cover the first shared-state recurrent kernel. A [later prefill experiment](amd-prompt-delta.md) replaces it on chunks of nine or more tokens.

On the RX 9070 XT, the 614-token receiving log reached **60.86 decode tokens/s** with GPU routing and the new kernels. The same engine using the earlier kernels reached 38.32 tokens/s. Throughput also increased with the default CPU router. The changes are ordinary WGSL and apply to both modes automatically.

## Measured performance

Median tokens per second across three warmed trials per row on Windows. The model was Qwen4-35B-A3B Q2_K, one greedy sequence, 64 cached experts per layer, a maximum prefill batch of 768, and a 2,048-token context. Both implementations use FP32 attention state. All trials started with an empty logical expert cache, no drafting and no prompt reuse. Profiling and model load time are excluded from the medians.

| Routing | Prompt | Previous prefill | Current prefill | Previous decode | Current decode | Decode gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GPU, 40 layers | 37 tokens, primes | 148.91 | 181.23 | 56.52 | 65.23 | 15.4% |
| GPU, 40 layers | 614 tokens, log | 294.06 | 384.53 | 38.32 | 60.86 | 58.8% |
| CPU, default | 37 tokens, primes | 114.94 | 136.97 | 45.97 | 50.81 | 10.5% |
| CPU, default | 614 tokens, log | 286.00 | 377.40 | 32.99 | 45.89 | 39.1% |

The GPU-routing comparison holds the host-visible expert banks fixed at 40 layers. The CPU-routing comparison uses the same memory-mapped GGUF files for both sets of kernels. The new kernels require no additional persistent cache allocation. The [optional GPU router](../../guides/gpu-routing.md) still requires 312 MiB of host-visible storage per enabled layer, or 12.19 GiB for all 40.

### What contributed to decode speed

| Receiving log, GPU routing | Median decode tokens/s | Median decode time for 110 steps |
| --- | ---: | ---: |
| Previous kernels | 38.32 | 2.87 s |
| New attention only | 54.25 | 2.03 s |
| New attention and recurrent kernels | 60.86 | 1.81 s |

The two changes together also reduced median prompt processing time from 2.09 s to 1.60 s. A separate profiled trial measured the full attention stages at 974 ms before and 124 ms after, and the recurrent stages at 537 ms before and 359 ms after, across the 110 decode steps. These are GPU timestamps for whole stages, including projections. Host waits overlap GPU work. Use the unprofiled trials for user-visible performance comparisons.

All 36 timed trials and 12 additional profiles matched the saved token IDs, end-of-sequence status and expert misses for their workloads. The answers contained 26 and 110 visible tokens. The benchmark checks these values against a fresh control during execution. Only this Radeon and these workloads were measured. Other devices, longer prompts or other model formats can behave differently.

[Recorded trial data](../data/amd-kernel-trials.csv) · Local GPU routing records · Local default routing records

## Implementation

- Attention groups 64 positions in each KV cache page. Keys use channel-major order for adjacent reads across positions. Values use position-major order for adjacent reads across output channels. The first dispatch computes query-key scores for independent blocks of positions. The second handles four 64-channel tiles per head and preserves the original softmax reduction and per-channel accumulation order. The scores use token scratch that becomes available again before expert execution.
- Each recurrent workgroup owns 32 columns of one 128 × 128 state matrix. It loads those columns into 16 KiB of workgroup memory, processes the batch sequentially and writes the final state once. Loads, stores and predictions process eight entries per iteration. The scalar state update retains its original order. Expanding that update introduced small rounding differences in the fixtures and was discarded.
- The previous shaders are compiled only for tests. The Vulkan parity fixture checks attention outputs and every recurrent state word against those shaders. It covers the 64-position boundary, causal masking, partial batches and position 2,047. The model tests cover prefix reuse and speculative rollback.

## Reproduction

Unload other models first. Run from the project root with the three GGUF shards already on disk. The benchmark warms each variant, reverses execution order between rounds, then adds one separately profiled trial per variant. Use a new file name for each run. Set `MOE_GPU_LAYERS` to `0` to repeat with CPU routing.

```powershell
cargo test --release --offline --locked --lib mixer_parity -- --ignored --nocapture
$env:MOE_GPU_LAYERS = "40"
$env:MOE_ROUNDS = "3"
$env:MOE_MIXER_FILE = "artifacts/kernel-trials.jsonl"
cargo test --release --offline --locked --lib compare_mixers -- --ignored --nocapture
Remove-Item Env:MOE_GPU_LAYERS, Env:MOE_ROUNDS, Env:MOE_MIXER_FILE
```

Set `MOE_CASE` to `primes` or `log` to restrict a run to one prompt. For the older `compare_variants` benchmark, `MOE_REFERENCE_MIXERS=1` selects the previous attention and recurrent kernels.
