# Qwen4 DFlash 2 on the Radeon RX 9070 XT

These measurements compare fixed seven-token drafting with greedy decoding. The optional neural drafter improved the prime list and Rust prompt on this Windows system. Greedy was faster for the receiving log and story. See the [three-way comparison with Auto](amd-auto-draft.md) for the policy that can switch during a request.

## Results

The [trial CSV](../data/amd-dflash-trials.csv) includes the warm-ups. Each rate below is the median of three measured generations per mode. Speedup divides the two median decode rates. Prompt and output counts refer to the target tokenizer. The code response reached the 192-token limit. The other three reached end of sequence.

| Workload | Prompt / output | Greedy tok/s | DFlash 2 tok/s | Speedup | Accepted | Repairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First eight primes | 37 / 26 | 62.48 | 143.86 | 2.30× | 22/26 (84.6%) | 1 |
| Receiving log | 614 / 113 | 51.69 | 43.66 | 0.84× | 68/292 (23.3%) | 43 |
| Rust common prefix | 53 / 192 | 63.70 | 108.36 | 1.70× | 155/248 (62.5%) | 23 |
| Violin maker story | 55 / 188 | 66.29 | 41.45 | 0.63× | 79/730 (10.8%) | 106 |

The 12 measured pairs all matched on every output ID and the end-of-sequence flag. The first answer listed the requested primes. The log answer retrieved 119 grams for bin 17. Token agreement tests the decoding implementation. It does not establish correctness of the generated code or general answer quality.

| Workload | Greedy prefill + decode, ms | DFlash 2 prefill + decode, ms | Of which drafting, ms | Target decode batches with DFlash 2 | Target routing waits with DFlash 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| First eight primes | 621 | 385 | 19.0 | 4 | 160 |
| Receiving log | 3605 | 4098 | 397.3 | 45 | 1,800 |
| Rust common prefix | 3259 | 2028 | 234.1 | 36 | 1,440 |
| Violin maker story | 3101 | 4801 | 693.4 | 109 | 4,320 |

Timing starts after tokenization and excludes model loading. Decode counts advances after the first token from prefill, including the final end-of-sequence decision when present. Its wall time includes proposing, readback, target verification and state repair. Each time column is a separate median. `draft_ms` measures proposal calls, including the GPU work, readback and CPU scoring. Projection of accepted context and repairs are outside that counter. Profile tables describe target passes and target transfers. Their stage totals exclude separate drafting and repair dispatches.

### How to interpret the difference

A full verification batch contains the last committed token and up to seven guesses. A long accepted prefix pays for the extra work. In the story, 106 batches needed state repair. The verifier in this experiment used CPU expert scheduling for multi-token batches, with a routing wait per layer. See the [paired GPU routing measurements](amd-verify-routing.md) for the current implementation.

A separate diagnostic fed known-correct tokens from the log through the verifier. At widths 1, 2, 4 and 8, median rates over four measured runs were 61.05, 75.78, 132.16 and 171.69 tokens/s. These optimistic rates omit the draft model, state snapshots and rejection. Absolute timings varied between runs, including the greedy control. Use the paired results above for comparisons.

A separate subgroup reduction experiment on the log gave 61.09 tok/s with standard reductions, 61.09 for expert changes alone, 61.52 for dense projections alone and 61.43 for both. All four used identical output IDs and 6,279 decode cache misses. The difference was under 1%, so the subgroup kernels remain test-only.

## Run locally

Use the [three Q2_K shards and build instructions](../../guides/native.md#native-qwen4-generation). The [RadixArk model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/README.md) describes a BF16 draft model evaluated against an NVFP4 target. This test uses our Q2_K target, one sequence, greedy decoding, thinking off and a 2,048-token total context. Acceptance can change with target quantization, prompt and sampling settings.

The verified draft checkpoint is 790,326,352 bytes. Run the following from the project root for a fresh installation. Keep the drafter under the project root even if the target uses a custom `--dir`.

```powershell
$rev = '162f0a55c9d0649a91eaf7d4514df15f6c5c95c8'
$dir = 'artifacts/qwen4-dflash2'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
foreach ($file in 'config.json','LICENSE','README.md','model.safetensors') {
    $out = Join-Path $dir $file
    if (!(Test-Path -LiteralPath $out)) {
        curl.exe --fail --location --retry 3 --output "$out.partial" "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/$rev/$file"
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $file" }
        Move-Item -LiteralPath "$out.partial" -Destination $out
    }
}
$sha = (Get-FileHash "$dir/model.safetensors" -Algorithm SHA256).Hash
if ($sha -ne '50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d') { throw 'DFlash 2 checksum mismatch' }
```

Use one engine at a time. Unload any active console model before the CLI or tests. The 40 GPU routing layers require [host-visible expert banks](../../guides/gpu-routing.md). Omit `--gpu-route-layers 40` and `--prefill-kernel f16` on adapters without the required features.

```powershell
cargo run --release --locked -- native --dflash --draft 7 --gpu-route-layers 40 --cache-policy adaptive --prefill-kernel f16 --prompt "List the first eight prime numbers in ascending order, separated by commas." --tokens 40
cargo run --release --locked -- console --native --dflash --gpu-route-layers 40 --cache-policy adaptive --prefill-kernel f16 --port 8750
```

In Chat → Settings → DFlash 2 choose **Fixed · 7 tokens** to allow all seven proposals or **Off · Greedy** for the control. With a positive limit below seven, the neural model still processes eight positions, then verification uses the shorter prefix. In the CLI, `--dflash` alone defaults to seven. Without the neural checkpoint flag, a positive numeric `--draft` selects prompt lookup. The resident drafter needs about 511 MiB of GPU weights, 20 MiB of FP32 KV state, 8 MiB of saved target inputs and 243 MiB of CPU codebooks, plus temporary loading memory.

## Implementation

- [draft.rs](../../../src/qwen4/draft.rs) checks the fixed architecture, shapes and BF16 tensor types. It uses the target embeddings and vocabulary projection. Five target features from layers 19, 23, 27, 31 and 35 are read at the next hyperconnection, then projected into draft attention context. See [Basalt's Qwen4 layer](https://github.com/jesdga95/basalt/blob/main/src/models/qwen4exp/prefill/layer.cpp) and the [SGLang implementation](https://github.com/sgl-project/sglang/blob/244c62eea2bece70e735ebcfc61f3c17b0626e63/python/sglang/srt/models/dflash.py).
- [WGSL kernels](../../../src/qwen4/kernels/draft.wgsl) run grouped convolutions and causal grouped-query attention. Four ranking passes reduce 248,320 logits per position to 16 candidates, with lower IDs winning ties. The CPU applies the rank-256 selector to those candidates. Readback fell from 6,960,128 to 8,064 bytes per draft batch. The full-logit and compact versions agreed on tokens, stopping, acceptance, repairs and decode misses across all 32 runs including warm-up.
- [Generation](../../../src/qwen4/generate.rs) commits only the target-verified prefix and the target's next token. On rejection, [state recovery](../../../src/qwen4/layer.rs) restores recurrent snapshots and reapplies the saved inputs for committed positions. It skips the expert and output projections. Future KV entries remain masked and are overwritten before use. Switching from greedy to neural drafting rebuilds the draft context. A short remaining context falls back to ordinary decode.

## Reproduce the comparison

The harness loads the drafter for both modes, uses 64 slots per layer with adaptive eviction, resets logical residency before each request and disables profiling and prefix reuse. Round zero warms both modes. Rounds 1–3 alternate which mode starts. Use a fresh file name on each run. The [prompts and benchmark](../../../src/qwen4/bench.rs) are versioned with the engine.

```powershell
New-Item -ItemType Directory -Force -Path artifacts/results | Out-Null
$env:MOE_GPU_LAYERS = '40'
$env:MOE_CASE = 'primes,log,code,story'
$env:MOE_ROUNDS = '3'
$env:MOE_CPU_VERIFY = '1'
$env:MOE_DFLASH_FILE = 'artifacts/results/dflash-reproduction.jsonl'
cargo test --release --offline --locked --lib compare_neural -- --ignored --nocapture
Remove-Item Env:MOE_DFLASH_FILE, Env:MOE_CPU_VERIFY
cargo test --release --offline --locked --lib verify_neural_chat -- --ignored --nocapture
cargo test --release --offline --locked --lib gpu_draft_candidates -- --ignored --nocapture
```

For the separate diagnostics set `MOE_VERIFY_FILE` or `MOE_REDUCTIONS_FILE` to a new JSONL path and run the ignored test `verification_ceiling` or `compare_reductions`, respectively.
