# Quantized expert matrices on the Radeon RX 9070 XT

This report covers the original 16-row matrix kernel. The [follow-up experiment](amd-grouped-prefill.md) compares it with the current paired tiles and host scheduling changes at a larger, fixed expert cache size.

**The 614-token log took 172 ms less to process before the first prediction.** For the 769-token retrieval prompt the saving was 236 ms. Use this optional mode for longer prompts when small changes in wording are acceptable. The portable default remains `--expert-kernel standard`.

## Prompt processing

Windows, RX 9070 XT, native Rust Qwen4-35B-A3B Q2_K on wgpu/Vulkan, one conversation. Both modes used the same 40 packed routing banks, adaptive eviction, profiled cache layout, automatic prompt routing, tiled FP16 dense projections and DFlash 2 Auto. Each trial reset the logical cache and disabled prefix reuse. One device and one model stayed loaded for the entire comparison.

| Prompt | Standard tok/s | Matrix tok/s | Rate change | Standard ms | Matrix ms | Matrix assignments |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 37 tokens, primes | 200.27 | 200.32 | +0.03% | 184.8 | 184.7 | 0% |
| 128 tokens, code recall | 326.07 | 332.81 | +2.07% | 392.6 | 384.6 | 78.6% |
| 257 tokens, code recall | 409.65 | 440.34 | +7.49% | 627.4 | 583.6 | 89.1% |
| 614 tokens, receiving log | 475.25 | 548.40 | +15.39% | 1,292.0 | 1,119.6 | 95.4% |
| 769 tokens, code recall | 501.38 | 592.72 | +18.22% | 1,533.8 | 1,297.5 | 96.7% |

Medians of four unprofiled runs per mode, alternating which ran first. Round 0 warmed each configuration. Round 5 enabled GPU timestamps and is excluded from the medians. Times include the first prediction and exclude tokenization, model loading and server overhead. The share of matrix assignments divides real tile rows by prompt tokens × 40 layers × 8 routed experts. The 37-token prompt never used the new shader. Small timing differences on that prompt reflect variation between runs.

On the profiled log run the routed expert stage took 325.57 ms with matrices and 445.51 ms with the original kernel. On the 769-token prompt those times were 382.43 and 544.52 ms. These are single diagnostic measurements. [All 60 prompt trials](../data/amd-expert-matrix-trials.csv)

## Correctness

All 60 generations passed their task checks and repeated the same token IDs and stop behavior within each configuration. The primes task checks the sequence of eight numbers. Three retrieval prompts require the exact answer 583. The log check looks for 119, and both outputs were inspected for bin 17 and the unit grams. The matrix answer on the log shared 76 output tokens with the control before the wording changed. That accounts for all six differences from the standard output, including warm-up and profiling. The other 54 generations matched their standard control exactly. These prompts are a limited functional check.

An isolated GPU test uses six actual experts per layer from layers 0, 21 and 39. It covers groups of 1, 7, 8, 16, 17 and 33 assignments, nonconsecutive top-eight ranks, mixed scalar and matrix work, unused output rows and tile padding. The maximum relative L2 error of a weighted 2,048-value output against the standard WGSL kernel was 0.000621. Unassigned rows retained their sentinel values. The CLI also retrieved 583 on a separate 161-token prompt using 16 slots per layer and no packed routing banks.

## Execution

The host scheduler pins slots before grouping jobs. When a prompt chunk has more than eight rows, each slot selected at least eight times in a wave gets one or more 16-row tiles. Smaller groups use the existing FP32 expert kernel. Each tile retains its original assignment index and probability. Negative indices mark padding. Only real rows contribute to the final top-eight sum.

Each 64-invocation workgroup computes 16 assignments by 32 output features. It loads 64 input features at a time, expands Q2_K gate and up or Q4_K down weights into shared FP16 arrays and issues 16×16×16 cooperative multiply-adds with FP32 accumulation. The gate and up results feed SwiGLU together. The down projection writes weighted contributions back to their original ranks. The weight files and persistent VRAM allocation are unchanged.

The matrix scheduler acts only on host-planned waves. With `--prefill-routing auto` and 40 packed banks, 9–63 token chunks keep the original GPU scheduler. Chunks of 64 or more use host scheduling and can use expert matrices. Forcing GPU prompt routing on all layers skips expert matrices even when configured. Decode and speculative verification keep the original expert shader. No extra GPU readback is required by the matrix kernel.

## Running and switching

Check `portable-moe info` for compatible matrix prefill. Both dense and expert matrix kernels require the same experimental wgpu capability, 32- or 64-lane subgroups and non-saturating FP16 input with FP32 accumulation. Use a fresh process with `CUBECL_WGPU_DEFAULT_DEVICE` unset. Explicit matrix mode reports an error on an unsupported device. Standard mode requires no cooperative matrices.

```powershell
cargo run --release --offline --locked -- console --native --dflash --gpu-route-layers 40 --cache-policy adaptive --cache-layout profiled --prefill-kernel f16 --prefill-routing auto --expert-kernel matrix --port 8755
```

**Chat → Settings → Prompt experts** selects Matrix FP16 or Standard FP32 when the console starts with matrix support. The API accepts `"expert_kernel": "matrix"` or `"expert_kernel": "standard"` on native jobs. Switching clears prefix reuse but keeps expert weights resident. The report fields `expert_matrix_rows` and `expert_matrix_tiles` distinguish real assignments from allocated tiles. A short prompt can report zero. Library callers can use `Engine::load_with_kernels` with `ExpertKernel::Matrix`, followed by `set_expert_kernel`.

## Decode experiment

Two separate subgroup kernels reduce the same FP32 partial sums using 32 or 16 lanes per output. The 64-lane reference uses a shared-memory tree. With 32 lanes each invocation handles two partials and with 16 it handles four. Subgroup shuffles preserve the order of the tree. These implementations remain test-only.

| Lanes per output | Greedy tok/s | DFlash 2 Auto tok/s |
| --- | ---: | ---: |
| 64, reference | 65.95 | 88.16 |
| 32 | 66.35 | 88.24 |
| 16 | 65.41 | 87.47 |

Each cell pools nine timed requests across the primes, Rust and story prompts, with three rotations and a maximum of 64 generated tokens. The first prediction belongs to prefill. Decode counts the end-token decision. Round 0 is a warm-up and round 4 is profiled. All 90 runs matched the greedy reference IDs and stop condition with zero per-layer decode routing waits. The 32-lane change was +0.61% greedy and +0.09% Auto. This is too small to recommend changing the default. [All 90 decode trials](../data/amd-expert-lanes-trials.csv)

## Reproduce

Unload other full models first. Run from the project root with the local Q2_K shards and DFlash 2 checkpoint. Use new output filenames for each run.

```powershell
cargo test --release --offline --locked --lib matrix_expert_parity -- --ignored --nocapture
$env:MOE_EXPERT_FILE = "artifacts/expert-matrix.jsonl"
$env:MOE_ROUNDS = "4"
$env:MOE_CASE = "primes,edge128,edge257,log,edge769"
cargo test --release --offline --locked --lib compare_expert_matrices -- --ignored --nocapture
$env:MOE_LANES_FILE = "artifacts/expert-lanes.jsonl"
cargo test --release --offline --locked --lib compare_expert_lanes -- --ignored --nocapture
```
