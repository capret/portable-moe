# GPU routing for grouped Qwen4 experts

The [next benchmark](amd-prompt-delta.md) holds this routing policy fixed and measures the change to DeltaNet prompt processing.

The [expert transfer benchmark](amd-expert-pipeline.md) compares serial and interleaved copies with the same routing policy and updated DeltaNet kernel.

**The Radeon RX 9070 XT reached the first prediction 55 ms sooner with an empty expert cache and 17 ms sooner with warm weights on the 614-token receiving log.** The GPU scheduled all 40 layers. Per-layer routing readbacks fell from 40 to zero. The engine still checks progress four times and reads the prediction and routing feedback once for that chunk.

The automatic policy now uses the GPU on chunks of **512 or more tokens** with `--expert-kernel matrix`, 40 GPU routing layers and an average of at least 64 slots per layer. Warm 128- and 257-token chunks regressed in forced GPU mode, so 64–511 tokens stay on the host scheduler in Auto. The existing 9–63 token policy is unchanged. This threshold comes from one GPU and a small sample. It applies to each new chunk after prefix reuse.

## Measurements

Windows on 13 December 2026, RX 9070 XT 16 GB, Rust wgpu/Vulkan, Qwen4-35B-A3B Q2_K. Both variants ran the [grouped expert kernels](amd-grouped-prefill.md) with FP16 dense prefill, 40 packed banks, 5,720 slots in the profiled layout, adaptive eviction and a 2,048-token context. We used a fixed slot count to isolate scheduling. Model loading and tokenization are excluded. The drafter stayed loaded in both modes. DFlash 2 used the full vocabulary and adaptive verification with up to seven guesses.

Each cell shows median prefill tokens per second from four timed rounds. The first variant alternated across rounds. Each variant cleared logical expert residency before the cold request, then repeated the request with the same weights cached. Prompt prefix reuse was disabled. One warm-up and one separate profiling run per setting were excluded.

| Prompt | Draft | Cold host | Cold GPU | Change | Warm host | Warm GPU | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128, code recall | DFlash 2 | 397.45 | 436.15 | +9.7% | 724.99 | 708.25 | −2.3% |
| 257, code recall | DFlash 2 | 554.65 | 602.36 | +8.6% | 846.81 | 841.11 | −0.7% |
| 512, code recall | DFlash 2 | 725.38 | 774.73 | +6.8% | 947.41 | 952.65 | +0.6% |
| 614, receiving log | DFlash 2 | 721.95 | 771.98 | +6.9% | 876.78 | 898.74 | +2.5% |
| 614, receiving log | Off | 724.53 | 777.09 | +7.3% | 888.59 | 910.71 | +2.5% |
| 769, code recall | DFlash 2 | 807.34 | 851.98 | +5.5% | 977.20 | 986.42 | +0.9% |

The 769-token input used a 768-token chunk followed by one prediction row. For 512 and 769 tokens the warm gains were under 1% and could reflect normal timing variation.

### Receiving log with DFlash 2

| Metric | Cold host | Cold GPU | Warm host | Warm GPU |
| --- | ---: | ---: | ---: | ---: |
| Prefill through first prediction, ms | 850.48 | 795.36 | 700.29 | 683.18 |
| Decode, tok/s | 94.80 | 93.57 | 94.50 | 93.59 |
| Prefill plus decode, ms | 2,031.21 | 1,992.37 | 1,885.95 | 1,881.12 |
| Expert fills during prefill | 7,023 | 7,023 | 2,192 | 2,192 |

We computed the total for each request before taking the median. The decode path is shared. Small changes in decode timing offset most of the warm prefill gain for this 112-token answer. Prompt readback decreased from 25,149,444 to 785,924 bytes (96.9%), including the first predicted token. Weight transfers stayed at 8,975,056,896 bytes cold and 2,801,270,784 bytes warm.

In a separate warm profile, host time spent on prompt routing and validation fell from 38.39 to 1.37 ms. The GPU spent 290.53 ms on recurrent layers, 207.85 ms on routed experts including fills, and 93.62 ms on projections and routing. Host-planned weight copies occur outside the routed expert GPU pass, so the routed-stage times have different boundaries. These are individual diagnostic measurements.

All [144 requests](../data/amd-matrix-routing-trials.csv), including 96 timed runs, matched generated token IDs and stopping behavior for each prompt. The log answered 119 grams for bin 17 and the code recall tasks returned 583. All matched pairs agreed on the numbers of matrix assignments, tiles, pairs and expert fills.

## How the grouped GPU path works

- The ranker selects eight experts per token on the GPU. Each lane of the planner owns one expert and compacts its chosen token indices in place while computing demand. The resulting order follows token position.
- The planner reserves cache slots and writes indirect dispatch counts for weight fills and the gate/up and down projections. Experts with fewer than eight assignments stay on the scalar kernel. Larger groups use the existing 32-row paired and 16-row single tiles with FP16 inputs and FP32 accumulation. Padding stays in the idle first row of logits scratch. Each group retains its original token, rank and probability.
- Rust receives the selected expert IDs and slots with the result of each chunk. It checks the schedule for each layer independently in parallel, including placement and eviction. The matrix counts are reconstructed from the verified IDs. Slot mismatches abort the request and invalidate affected cache mappings. GPU progress checks still run every eight layers for long chunks so a user can cancel.
- The profiler records the timestamp copy in a second command buffer in the same submission. In the pilot, reading the resolve buffer in the first command buffer sometimes attributed a whole prefill to the subsequent decode. This change adds no host wait. Use the unprofiled timings for performance comparisons.

### Precision

The first pilot with GPU routing answered 119 grams, then changed wording after the first 40 output tokens. A layer-level comparison found that gaps between router scores near an exponential rounding boundary could move a probability by one unit in the last place. When matrix experts and GPU routing are available, the engine builds one shared lookup table using Rust's exponential at load time. It indexes rounding boundaries and host-specific results for positive score gaps from 2⁻²⁵ up to 80. The shader still computes the ordinary cases using the polynomial. For gaps of 80 or more it uses the shader exponential. The full table occupied 9,309,772 bytes here, including the original 655,368-byte base table.

The corrected test matched Rust on all 393,216 normalized weights in a seeded Vulkan run. The original path differed on 12 of 73,728. The GPU planner tests also cover mixed scalar and matrix jobs, partial tiles, slot placement, invalid inputs, both cache policies and eight capacities from 44 through 256. Matching this sample does not guarantee identical results on other prompts, drivers, GPUs or host math libraries.

## Reproduce

Run with the installed Qwen4 Q2_K shards and DFlash 2 checkpoint. Unload competing models first. Choose unused filenames. The comparison checks the forced `cpu` and `gpu` policies in one process per draft mode. The automatic policy keeps the host on 128- and 257-token chunks, so those GPU columns are experiments.

```powershell
$env:MOE_CASE = "log,edge128,edge257,edge512,edge769"
$env:MOE_SLOTS = "143"
$env:MOE_ROUNDS = "4"
$env:MOE_MAX_TOKENS = "256"
$env:MOE_DRAFT = "7"
$env:MOE_MATRIX_ROUTE_FILE = "artifacts/results/routing-dflash.jsonl"
cargo test --release --offline --locked --lib compare_matrix_routing -- --ignored --nocapture

$env:MOE_CASE = "log"
$env:MOE_DRAFT = "0"
$env:MOE_MATRIX_ROUTE_FILE = "artifacts/results/routing-greedy.jsonl"
cargo test --release --offline --locked --lib compare_matrix_routing -- --ignored --nocapture

python tools/summarize_grouped_prefill.py --routing artifacts/results/routing-dflash.jsonl artifacts/results/routing-greedy.jsonl --csv artifacts/results/routing.csv
cargo test --release --offline --locked --lib qwen4::prompt:: -- --ignored --nocapture --test-threads=1
cargo test --release --offline --locked --lib matrix_expert_parity -- --ignored --nocapture
cargo test --release --offline --locked --lib mixed_matrix_routing -- --ignored --nocapture
```
