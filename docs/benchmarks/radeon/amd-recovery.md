# Recurrent state during Qwen4 verification

The compact update journal raised pooled decode throughput **5.0% with a seven-token limit** and **2.9% with Auto** on an AMD Radeon RX 9070 XT under Windows. Both configurations used DFlash 2 with a full vocabulary and adaptive verification. All 144 timed runs and 36 warm-ups matched the nine greedy controls on every token and stop flag. They also matched the saved controls from the [earlier verification experiment](amd-verify-window.md).

## Decode throughput in tokens per second

| Workload | 7 snapshot | 7 journal | Change | Auto snapshot | Auto journal | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prime list | 171.81 | 174.11 | +1.3% | 165.04 | 166.50 | +0.9% |
| Receiving log | 82.50 | 87.30 | +5.8% | 85.22 | 87.79 | +3.0% |
| Rust common prefix | 136.68 | 143.05 | +4.7% | 133.61 | 138.58 | +3.7% |
| Violin maker story | 66.99 | 71.05 | +6.1% | 72.53 | 73.51 | +1.4% |
| JSON squares | 206.76 | 205.13 | -0.8% | 187.34 | 187.99 | +0.3% |
| Sunset, English | 86.36 | 91.53 | +6.0% | 75.63 | 80.86 | +6.9% |
| Sunset, Chinese | 74.81 | 79.45 | +6.2% | 73.86 | 74.60 | +1.0% |
| Python grouping | 142.26 | 145.61 | +2.4% | 124.04 | 126.56 | +2.0% |
| Arithmetic, Chinese | 114.67 | 120.65 | +5.2% | 116.29 | 122.11 | +5.0% |
| **Pooled** | **101.60** | **106.64** | **+5.0%** | **99.29** | **102.20** | **+2.9%** |

The [trial CSV](../data/amd-recovery-trials.csv) includes warm-ups and controls in round zero. Each timed configuration advanced 3,132 positions in four rounds of nine prompts. Throughput is the sum of advances divided by total decode seconds including the final GPU wait (`settled_ms`). Prefill supplies the first token. Decode includes any final stop decision. Loading, prefill, HTTP and UI rendering are excluded. The cap was 96 output tokens, or 40 for primes.

With the seven-token limit, **both paths accepted 2,052 of 3,856 guesses**, computed 4,936 target rows and uploaded 169.70 GiB of expert weights. Of 984 verified blocks, 716 had at least one rejection. The old path copied 118.29 GiB of checkpoints and restores within GPU memory across these 36 requests. The journal eliminated those copies. Pooled speed rose in all four rounds. The JSON prompt accepted every proposal and ran 0.8% slower. Full acceptance avoids the old restore and repair, while the new path still has to commit the updates.

Auto adjusts its decisions using recent costs. The journal run made 604 draft calls versus 531 with snapshots and uploaded 158.53 GiB versus 156.52 GiB. Auto measures the whole policy, so the fixed-limit pair better isolates recovery. Time charged to a draft call can include queued work from the preceding block. These numbers compare two versions of the native engine on one GPU.

All trials used Qwen4-35B-A3B Q2_K, a profiled 64-slot average, adaptive expert caching, 40 GPU-routed layers, FP16 dense prefill, automatic prompt routing and matrix prompt experts. The console keeps expert weights warm and may reuse prefixes, so live rates can differ.

## How a block commits

The native Rust and wgpu engine verifies one known token (the anchor) and up to seven guesses. When the first guess fails, only the anchor advances the recurrent state. If all guesses match, the engine commits the entire block. The next sampled token belongs to the next forward pass.

Previously the engine copied the recurrent state before each multi-row verification. A mismatch required restoring the copy and rerunning the state-changing operations for DFlash 2. Prompt lookup replayed the accepted prefix through the full target model.

The [verifier](../../../src/qwen4/kernels/attention.wgsl) now leaves the live recurrent state unchanged. Each layer records raw convolution inputs, normalized keys, residuals, decay factors and sigmoid denominators in a small buffer region. Layer one also records its PLE convolution inputs. The [commit kernel](../../../src/qwen4/kernels/recovery.wgsl) applies the accepted updates in order, one thread per matrix element or history channel. It runs once per recurrent layer after the usual prediction readback. No additional GPU readback is needed. Attention already masks rejected KV rows and overwrites them when positions are reused.

The update multiplies the residual by the key before applying the gate with a fused multiply-add. Saving a rounded product of gate and residual changed low bits on this Radeon. The [Vulkan fixture](../../../src/qwen4/mixer_tests.rs) compares every visible mixer output and every live state value bit-for-bit. It also checks that verification leaves the previous state intact. Widths 2 through 8, every prefix length and both layer types give 70 state comparisons.

In the console, **Requests** shows total state commits and how many were partial. A partial commit means some guesses were rejected. The API keeps `state_repairs` as the partial count, adds `state_commits` for the total and keeps `replays` at zero for both proposal sources.

## Buffer sizes

| Additional recurrent buffers | Before | After |
| --- | ---: | ---: |
| Full checkpoint for 30 layers | 71.25 MiB | 0 |
| DFlash saved inputs or updates | 7.81 MiB | 13.43 MiB |
| Total with DFlash | 79.06 MiB | 13.43 MiB |

The DFlash path saves **65.625 MiB** in allocated buffer capacity. Without DFlash the old path allocated the checkpoint alone, so the saving is **57.82 MiB**. These figures exclude the unchanged live state, allocator overhead, attention KV and model weights. Each snapshot or restore used a 71.25 MiB device-local copy. Removing those copies leaves the normal state reads, journal writes and commit work in place.

## Reproduce

Use the [Qwen4 Q2_K and DFlash 2 weights](amd-dflash.md) and unload other instances of the model. Choose fresh output names for each run. The [paired test](../../../src/qwen4/bench.rs) includes the old snapshot implementation only in test builds. It alternates the execution order within each pair on a single loaded model. It resets logical expert residency between requests and disables chat prefix reuse.

```powershell
$env:MOE_CASE = 'primes,log,code,story,json,explain,zh,python,zh_math'
$env:MOE_MAX_TOKENS = '96'
$env:MOE_ROUNDS = '4'
$env:MOE_PAIR_PROFILE = '0'
$env:MOE_RECOVERY_FILE = 'artifacts/recovery.jsonl'
cargo test --release --locked --lib compare_recovery -- --ignored --nocapture
python tools/summarize_draft_vocab.py $env:MOE_RECOVERY_FILE --recovery --csv artifacts/recovery.csv
cargo test --release --locked --lib mixer_tests:: -- --ignored --test-threads=1
cargo test --release --locked --lib qwen4::verify_ -- --ignored --test-threads=1
```

The JSONL contains generated text and token IDs. The CSV retains only measurements. The [exporter](../../../tools/summarize_draft_vocab.py) checks token IDs, end-of-sequence flags, block counts, copied bytes, target rows, completeness and paired fixed-mode workloads.
