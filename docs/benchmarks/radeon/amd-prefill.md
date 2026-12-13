# Dense prompt projections on the Radeon RX 9070 XT

On a 614-token receiving log, the portable `f16` kernel shortened median prompt processing from 1.607 to 1.308 seconds. That saved about 299 ms before the first token. The experimental cooperative matrix path took 1.325 seconds. Both half-precision paths changed the wording while preserving the answer of 119 grams. The project keeps `standard` as its default.

## Choosing a mode

```powershell
cargo run --release --locked -- info
cargo run --release --locked -- console --native --gpu-route-layers 40 --cache-policy adaptive --prefill-kernel f16 --port 8749
```

Use a free port and load only one full model at a time. The same option is accepted by `native`. The GPU routing option adds 12.19 GiB of host-visible packed banks on this adapter and can be omitted. Routing and precision are independent.

- `standard` uses the existing four-token FP32 kernel for ordinary prefill.
- `tiled` needs no FP16 features. It changes the FP32 reduction order and is the closest measured alternative to the standard output.
- `f16` stores both operands in half precision in workgroup memory. The portable shader converts them to FP32 for its dot products and sums. It requires `SHADER_F16`.
- `matrix` opts into wgpu's experimental cooperative matrix feature. On the tested adapter it issues 16×16×16 operations using FP16 inputs and FP32 accumulation. Use a fresh process with `CUBECL_WGPU_DEFAULT_DEVICE` unset. The device must support the required non-saturating matrix shape and 32- or 64-lane subgroups. A missing capability produces a load error. Select a compatible mode explicitly.

The native library entry point is `Engine::load_with_prefill(dir, slots, PrefillKernel::F16)`. For `Matrix`, initialize the engine before any other use of the shared GPU. The console reports the configured mode under **Prefill kernel**. The request details and API report show `prefill_kernel` and `tiled_prompt_tokens`. The count includes completed rows in batches where the larger projections ran. A short request may have zero tiled rows.

## How it works

A 64-thread workgroup produces 32 tokens by 32 output channels, reducing blocks of 32 input features. It decodes quantized weights into shared memory and reuses them across the token tile. The portable kernels pad shared arrays to spread accesses across banks. The matrix kernel splits its outputs across one or two subgroups. All modes mask the final incomplete tile on write. The GGUF tensors keep their original representations on disk and in VRAM.

Eligible projections are Q8_0 and BF16 matrices within transformer layers, with both dimensions divisible by 32. Batches below 64 tokens retain the original kernel. The cutoff is per batch after any prefix reuse. A 769-token prompt therefore uses the optimized mode on 768 rows and the standard path on one, given a batch limit of 768. The cutoff avoids the slowdown observed when the second tile of a 37-token prompt contained only five valid rows. FP32 router matrices and the 260-row hyperconnection projections use the standard path. Expert computation, the final head, attention state, speculative verification and decode kernels are unchanged.

## Results

Median prefill tokens per second across four warmed runs of each combination on Windows, Qwen4-35B-A3B Q2_K. Runs used one greedy sequence, adaptive caching, 64 slots per layer, all 40 GPU routing banks enabled, 768 maximum prompt rows, profiling off, drafting off and no prefix reuse. Each case and mode had an untimed warm-up. The starting mode rotated between rounds. The test reset logical expert residency between trials and shared the same model and device. The reference ran on the same matrix-capable device with the standard shader.

| Prompt tokens and task | Standard | Tiled FP32 | Tiled FP16 | Cooperative matrix |
| --- | ---: | ---: | ---: | ---: |
| 37, primes | 178.95 | 179.40 | 179.36 | 179.51 |
| 64, code recall | 222.32 | 220.79 | 228.31 | 226.02 |
| 65, code recall | 221.04 | 219.69 | 229.41 | 227.47 |
| 128, code recall | 286.41 | 303.37 | 318.41 | 312.86 |
| 257, code recall | 344.99 | 377.85 | 402.64 | 393.54 |
| 614, receiving log | 382.08 | 444.96 | 469.37 | 463.26 |
| 769, code recall | 401.85 | 475.99 | 502.41 | 496.88 |

For the log, the three alternatives improved prefill throughput by 16.5%, 22.8% and 21.2% respectively. Median decode rates for the four modes were 60.95, 60.86, 61.13 and 61.35 tokens/s. The outputs had different lengths, so these small differences provide no evidence of faster decode. The close ranking between the two half-precision paths may vary by GPU and workload.

All 112 trials reached a stop token and passed their task checks. The primes check extracts the number sequence. The five code recall cases ask for the same three-digit code after different lengths of filler. The log check looks for 119, and the outputs of all four modes were inspected for the correct bin and units. Each mode repeated its own token sequence and termination behavior. Of 112 results including the reference runs, 104 matched the standard token IDs and stopping behavior exactly. The eight differences came from the two FP16 modes on the log. Standard and tiled FP32 generated 110 tokens. FP16 generated 113 and differed at the first token. Matrix generated 112 and matched the first 40 tokens. This small suite checks functionality and boundary handling. It does not establish broad model quality or equivalence on other adapters.

[All 112 measured trials](../data/amd-prefill-trials.csv)

## Reproduction

Run with the three local GGUF shards and a fresh output filename. The isolated projection test compares both Q8_0 and BF16 weights against the standard GPU kernel at 10 batch sizes, including 63, 64 and 65 rows. It checks finite results, untouched tail rows, exact small-batch fallback and relative L2 error below 0.001 for mixed precision or 0.00001 for tiled FP32. The 97-row mixed-precision fixtures measured relative L2 errors below 0.00028.

```powershell
$env:MOE_TEST_MATRIX = "1"
cargo test --release --offline --locked --lib projection_parity -- --ignored --nocapture --test-threads=1
$env:MOE_PREFILL_FILE = "artifacts/results/prefill-repro.jsonl"
$env:MOE_PREFILL_MODES = "standard,tiled,f16,matrix"
$env:MOE_GPU_LAYERS = "40"
$env:MOE_ROUNDS = "4"
$env:MOE_CASE = "primes,log,edge64,edge65,edge128,edge257,edge769"
cargo test --release --offline --locked --lib compare_prefill -- --ignored --nocapture --test-threads=1
Remove-Item Env:MOE_TEST_MATRIX, Env:MOE_PREFILL_FILE, Env:MOE_PREFILL_MODES, Env:MOE_GPU_LAYERS, Env:MOE_ROUNDS, Env:MOE_CASE
```

For non-matrix devices, omit `MOE_TEST_MATRIX` and remove `matrix` from the mode list. Also omit `f16` on devices without shader FP16. Set `MOE_GPU_LAYERS` to 0 for the CPU router.
