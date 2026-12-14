# First-request Qwen4 benchmark

[Benchmark index](README.md) · [Python runner](../../tools/bench_cold.py) · [Native model setup](../guides/native.md)

The [Basalt engine comparison](https://basaltllm.com/showcase/engine-comparison/) inspired the workload categories and timing formulas. The runner here uses the project’s own **Qwen4-35B-A3B** prompts. Keep the model, power setting, prompts and engine options fixed within a comparison.

## Protocol

- Start a new native CLI or loopback server for each prompt and engine. Time the first generation request after load. There is no warm-up generation or prompt reuse. OS file and driver caches can persist between processes.
- Use temperature zero, thinking off, one request, up to 256 output tokens and INT8 KV by default. The [published 5090 configuration](rtx-5090.md#reproduce) explicitly selects `--kv f16`. The runner uses an orchard JSON array, a multi-turn invitation, a short story and four numeric lookup tables. Only the long tables are designed to have specific approximate prompt lengths.
- The two portable-moe modes and llama.cpp share the same Q2_K files. The native tokenizer produces the complete chat IDs. Both native processes must agree, and llama.cpp receives those IDs directly. Basalt uses its own [NVFP4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) and chat template with the same message strings. Compare its timing separately.
- **Time to first token** starts after model load. The native CLI includes tokenization and uses the first visible output callback. llama.cpp uses the first streamed output token from the local HTTP request with pretokenized input. Basalt uses the first nonempty content delta from its chat API. HTTP processing, tokenization and stream buffering differ between these paths.
- **Prefill rate** divides prompt tokens by time to first token. **Decode rate** divides output tokens minus one by seconds between first and last output. Native and llama.cpp counts exclude the Qwen4 end marker. Basalt uses server-reported completion counts. These rates can differ from engine-internal timings.
- Checks cover JSON record shape, required text and long-prompt lookup. They do not measure general quality. Inspect any failed cases and compare output lengths. The harness retains failed checks in the results.

## Run

Build `cargo build --release --locked` and obtain the [DFlash 2 checkpoint](../guides/native.md#optional-dflash-2-decoding). For the CUDA comparison, set the path to a compatible llama.cpp server. Run from the project root, choosing a new output directory each time.

```sh
python tools/bench_cold.py --out artifacts/results/cold --llama-server ../llama.cpp/build/bin/llama-server --device CUDA0
```

For a shorter test, append `--cases structured conversation prose`. Use `--engines native llama` to skip DFlash. For a same-API comparison, build llama.cpp with Vulkan and add `llama-vk` to the engine list. Supply that executable via `--llama-vulkan-server` and select the device with `--vulkan-device Vulkan0`. Put at least one native mode before either llama.cpp entry so the runner can replay its prompt IDs.

| `--kernel` | Dense prompt projections | Routed prompt experts |
| --- | --- | --- |
| `standard` | FP32 | Standard |
| `f16` (default) | FP16 tiles | Standard |
| `matrix` | FP16 tiles | Cooperative matrices with transfer overlap enabled |
| `matrix-all` | Cooperative matrices | Cooperative matrices with transfer overlap enabled |

Check [matrix parity](../guides/kernels.md#verify-cooperative-matrix-support) before either matrix mode. Choose `--kv f16` or `--kv int8` independently of the kernel. For DFlash, `--draft-vocab reduced` restricts proposals to the shortlist and conversation tokens. The target verifies against its full vocabulary. The default is `full`.

Each server uses a fresh loopback port by default. The native modes use adaptive slot sizing, a tiered layout, an 11,080 MiB expert RAM limit and up to 40 GPU-routed layers. Set `--host-mib` and `--slots` to adjust the budgets.

### Long-document spot checks

The default lookup asks for the middle row. Change only the requested key with `--lookup-percent 25` or `--lookup-percent 75`. The table itself stays identical. Check the `check` column of each run's `metrics.csv`. A pass means the expected five-digit code appears in the first 80 characters. This check says nothing about the rest of the explanation.

```sh
python tools/bench_cold.py --out artifacts/results/lookup-25 --cases 100k 200k --engines native --kv f16 --kernel matrix-all --lookup-percent 25
python tools/bench_cold.py --out artifacts/results/lookup-75 --cases 100k 200k --engines native --kv f16 --kernel matrix-all --lookup-percent 75
```

Add the other engines and paths from the [5090 comparison](rtx-5090.md#reproduce) to test the same keys. For complete seven-case runs with a shifted key, pass the same `--lookup-percent` to `summarize_cold.py`. It rejects mismatched control prompts.

### Basalt

With a separate Basalt installation, an environment containing its Python requirements and the matching pack, run the same cases again. The runner launches the server module in that installation and binds to loopback. `--basalt-engine` can select a specific native engine executable.

```sh
python tools/bench_cold.py --out artifacts/results/cold-basalt --engines basalt --basalt-dir ../basalt --basalt-python ../basalt/.venv/bin/python --basalt-pack ../models/Qwen4-35B-A3B-NVFP4.basalt
```

The output directory contains `settings.json`, the messages, local logs, request reports and `metrics.csv`. Compare `messages_sha256` across all engines and `prompt_sha256` across both GGUF implementations. Native and llama.cpp output IDs are hashed separately from visible text. Basalt's stream supplies text and counts.

## Validate and compare

Run the [summary tool](../../tools/summarize_cold.py) on complete seven-case runs. It checks the message hashes, matching GGUF inputs, context and KV settings, token counts and timing formulas. When both native modes are present their output token and text hashes must match. It prints Markdown tables and marks failed task checks with `(!)`. Choose a new filename for the optional CSV export.

```sh
python tools/summarize_cold.py artifacts/results/cold/metrics.csv artifacts/results/cold-basalt/metrics.csv --csv artifacts/results/combined.csv
```

To compare a new native run against an existing control, pass the new metrics file and add `--llama-from artifacts/results/cold/metrics.csv` for the original llama.cpp entry. Use `--controls-from` with a five-engine CSV to retain both llama.cpp builds and Basalt. Each option imports complete series, including failed checks. Keep the machine, weights, KV format and server settings fixed. The [RTX 5090 report](rtx-5090.md#reproduce) gives the full command sequence.
