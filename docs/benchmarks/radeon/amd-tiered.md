# Fewer CPU routing stalls on the RX 9070 XT

The opt-in **tiered** layout increases the number of GPU-routed layers under a fixed host memory limit. It trades some dynamic cache capacity for complete layers. On this Qwen4 Q2_K test the trade reduced decode time on the receiving log. The short speculative prompt was slightly faster with the resident layout.

[100 measured requests](../data/amd-tiered.csv) · [Runner](../../../tools/bench_windows.ps1) · [Planner](../../../src/qwen4/layout.rs)

## Results

Both layouts used 4,160 GPU slots, an 11,080 MiB expert RAM cap and the same executable in the paired run (`spill-after`). Median decode tokens per second over five measured requests per cell, after a warm-up, with prompt reuse disabled.

| Prompt | Decoding | Resident | Tiered | Change |
| --- | --- | ---: | ---: | ---: |
| Receiving log, 614 tokens | Greedy | 82.36 | 92.41 | +12.2% |
| Receiving log | DFlash 2, seven proposals | 107.57 | 114.52 | +6.5% |
| First eight primes, 37 tokens | Greedy | 89.95 | 98.22 | +9.2% |
| First eight primes | DFlash 2, seven proposals | 257.48 | 252.44 | −2.0% |

The receiving log returned the expected 119 grams. The two prompts produced 111 and 26 tokens. Output token IDs matched across all trials. A separate hardware replay compared the first prompt chunk's selected experts across all 40 layers and the full output twice per layout.

| Receiving log metric | Resident | Tiered |
| --- | ---: | ---: |
| Full layers / GPU-routed layers | 2 / 37 | 5 / 40 |
| Packed host banks | 35 | 35 |
| Additional RAM cache limit | 159.66 MiB | 0 MiB |
| Greedy route readbacks during decode | 333 | 0 |
| DFlash route readbacks during decode | 138 | 0 |
| Greedy decode expert misses | 2,928 | 3,219 |
| DFlash decode expert misses | 3,807 | 4,196 |

GPU cache misses increased because five layers now contain all their experts. Eliminating the CPU routing round trips outweighed the extra transfers on the log. Greedy median prefill was 1,282 vs 1,290 tokens/s. Median prefill plus decode time fell from 1.824 to 1.677 seconds.

The earlier control binary ran slower (73.84 greedy and 94.81 speculative on the log). The table uses the same-build control to reduce that source of bias. Reversing decode order in a second tiered run gave 92.50 and 114.16 tokens/s. A separate adaptive run selected 5,000 slots and reached 94.16 and 117.60 tokens/s. That run had more VRAM available to experts.

## Placement

The planner evaluates the GPU routing prefix at each allocation attempt. It gives complete pools to high-demand layers within that prefix when the remaining host banks can cover the rest. It preserves the calibrated minimum per layer, leaves at least half of each donor's excess capacity available for reuse and keeps the total GPU payload unchanged. With insufficient space it tries shorter prefixes and falls back to the existing streaming path. With no host limit it keeps the profiled layout. Ordinary resident mode remains available.

## Reproduce on Windows

Use the [model and DFlash instructions](../../guides/native.md) and [build the console](../../guides/console.md). These tests require FP16 cooperative matrices and host-visible storage. Run GPU tests in separate processes to ensure the adapter is initialized with the right features.

```powershell
cargo build --release --locked
cargo test --release --locked --lib tiered_routing_replay -- --ignored --nocapture
./tools/bench_windows.ps1 -Mode tiered -Run paired -Slots 104 -ExpertHostMiB 11080 -Rounds 5
./tools/bench_windows.ps1 -Mode resident -Run paired -Slots 104 -ExpertHostMiB 11080 -Rounds 5 -DraftFirst
python tools/summarize_resident.py artifacts/results/paired --csv artifacts/paired.csv
```

One request at a time, 2,048-token context, FP16 KV, adaptive replacement, short windows, matrix experts, FP16 prefill, transfer overlap enabled. These results describe this Windows adapter and workload. The cap covers expert payloads and excludes weights mapped by the OS, other allocations and driver overhead.
