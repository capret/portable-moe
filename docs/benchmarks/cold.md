# First-request Qwen4 benchmark

[Benchmark index](README.md) · [Python runner](../../tools/bench_cold.py) · [Native model setup](../guides/native.md)

The [Basalt engine comparison](https://basaltllm.com/showcase/engine-comparison/) inspired the workload categories and timing formulas. Its published table uses Qwen3.8-Flash-Next on an RTX 5090 limited to 400 W. This suite uses original prompts and **Qwen4-35B-A3B**. A different model, power setting, prompt or engine revision can change the ranking.

## Protocol

- Start a new native CLI or loopback server for each prompt and engine. Time the first generation request after load. There is no warm-up generation or prompt reuse. OS file and driver caches can persist between processes.
- Use temperature zero, thinking off, one request, up to 256 output tokens and INT8 KV by default. The runner uses an orchard JSON array, a multi-turn invitation, a short story and four numeric lookup tables. Only the long tables are designed to have specific approximate prompt lengths.
- The two portable-moe modes and llama.cpp share the same Q2_K files. The native tokenizer produces the complete chat IDs. Both native processes must agree, and llama.cpp receives those IDs directly. Basalt uses its own [NVFP4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) and chat template with the same message strings. Compare its timing separately.
- **Time to first token** starts after model load. The native CLI includes tokenization and uses the first visible output callback. llama.cpp uses the first streamed output token from the local HTTP request with pretokenized input. Basalt uses the first nonempty content delta from its chat API. HTTP processing, tokenization and stream buffering differ between these paths.
- **Prefill rate** divides prompt tokens by time to first token. **Decode rate** divides output tokens minus one by seconds between first and last output. Native and llama.cpp counts exclude the Qwen4 end marker. Basalt uses server-reported completion counts. These rates can differ from engine-internal timings.
- Checks cover JSON record shape, required text and long-prompt lookup. They do not measure general quality. Inspect any failed cases and compare output lengths. The harness retains failed checks in the results.

## Run

Build `cargo build --release --locked` and obtain the [DFlash 2 checkpoint](radeon/amd-dflash.md). For the CUDA comparison, set the path to a compatible llama.cpp server. Run from the project root, choosing a new output directory each time.

```sh
python tools/bench_cold.py --out artifacts/results/cold --llama-server ../llama.cpp/build/bin/llama-server --device CUDA0
```

For a shorter test, append `--cases structured conversation prose`. Use `--engines native llama` to skip DFlash. The default `--kernel f16` uses FP16 prompt projections with standard experts. Choose `--kernel standard` on adapters without FP16. Use `--kernel matrix` only after checking cooperative matrix parity on the selected adapter. By default each server uses a fresh loopback port. The default GPU configuration uses adaptive slot sizing, a tiered layout, an 11,080 MiB expert RAM limit and a maximum of 40 GPU-routed layers. Set `--host-mib` and `--slots` to adjust the budgets.

With a separate Basalt installation, an environment containing its Python requirements and the matching pack, run the same cases again. The runner launches the server module in that installation and binds to loopback. `--basalt-engine` can select a specific native engine executable.

```sh
python tools/bench_cold.py --out artifacts/results/cold-basalt --engines basalt --basalt-dir ../basalt --basalt-python ../basalt/.venv/bin/python --basalt-pack ../models/Qwen4-35B-A3B-NVFP4.basalt
```

The output directory contains `settings.json`, the messages, local logs, request reports and `metrics.csv`. Compare `messages_sha256` across all engines and `prompt_sha256` across both GGUF implementations. Native and llama.cpp output IDs are hashed separately from visible text. Basalt's stream supplies text and counts.

## Validate and compare

Run the [summary tool](../../tools/summarize_cold.py) on complete seven-case runs. It checks the message hashes, matching GGUF inputs, context and KV settings, token counts and timing formulas. It prints Markdown tables and marks failed task checks with `(!)`. Choose a new filename for the optional CSV export.

```sh
python tools/summarize_cold.py artifacts/results/cold/metrics.csv artifacts/results/cold-basalt/metrics.csv --csv artifacts/results/combined.csv
```

To compare a new native run against an existing control, pass the new metrics file and add `--llama-from artifacts/results/cold/metrics.csv`. This selects only the llama.cpp rows from the earlier run. Keep the machine, weights and server settings fixed. The [RTX 5090 report](rtx-5090.md#reproduce) gives the full command sequence.
