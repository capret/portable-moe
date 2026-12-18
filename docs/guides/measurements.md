# Reference engines on Windows

[Documentation](../README.md) · [Benchmark index](../benchmarks/README.md) · [Radeon comparison](../benchmarks/rx-9070-xt.md) · [Linux first-request protocol](../benchmarks/cold.md)

The [Windows runner](../../tools/bench_windows.ps1) starts and stops one engine per invocation. Prepare the [three Q2_K shards](native.md#native-qwen4-generation) first. All engines read those weights or a local conversion. Choose a fresh run name. Keep the raw logs in `artifacts/results/`.

## llama.cpp Vulkan

Extract the Windows Vulkan x64 archive from [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) so that `artifacts/llama-b13171/llama-server.exe` exists. The comparison runner uses a 2,048-token context, a 1,024 MiB fit target and one request at a time.

To check the installation separately, start the [standalone reference server](../../tools/start_qwen_server.ps1). This smoke test uses different settings from the benchmark. Run the client in another terminal, then stop the standalone server before benchmarking.

```powershell
./tools/start_qwen_server.ps1
# In another terminal
python tools/smoke_qwen.py --output artifacts/results/qwen4-smoke.json
```

## Strata HIP

Use the [Control 0.1.78 Windows archive](https://github.com/Niko1221/Strata/releases/tag/v0.2.29) under `artifacts/strata/` and [Windows HIP rx9070 Q4 Lite 0.1.76](https://github.com/Niko1221/Strata/releases/tag/v0.2.28) under `artifacts/strata/hip/`. Check that `hip/strata.exe` exists. Allow about 18 GiB of extra disk space. Keep the original shards in place.

The [adapter](../../tools/prepare_strata_q2k.py) prepares Strata's weight layout from the existing GGUF files. Run the conversion once. It refuses to overwrite an existing trunk or configuration. Use `--verify-only` to recheck the trunk. The packer's BF16 conversion and the runtime's projection quantization can change output tokens.

```powershell
$py = "artifacts/strata/python/python.exe"
& $py tools/prepare_strata_q2k.py
& $py artifacts/strata/tools/iq_pack.py --gguf artifacts/strata/q2k/trunk40.gguf --out artifacts/strata/q2k/pack --compat-bf16
& $py tools/prepare_strata_q2k.py --config-dir artifacts/strata/q2k
```

## Run and validate

Follow the [Radeon commands](../benchmarks/rx-9070-xt.md#reproduce). The [client](../../tools/bench_reference.py) records prompt and answer lengths, cache use and timings. The [summary tool](../../tools/summarize_resident.py) checks the answers, prompt cache, native token replay and expert budgets before reporting medians. Retain all timed trials for the configuration you report.
