# Documentation

Start with the [quick start](../README.md#quick-start) to check your GPU. Use the guides below to configure an engine, investigate memory pressure or reproduce measurements.

## Running a model

| Guide | Topics |
| --- | --- |
| [Native inference](guides/native.md) | Qwen4 checkpoint, DFlash 2, greedy generation and verification |
| [Monitoring console](guides/console.md) | Frontend build, local API, chats, request inspection and telemetry |
| [Serving](guides/serving.md) | Context length, concurrent requests, prefix sharing and KV precision |
| [Expert caching](guides/caching.md) | GPU routing, memory budgets, full layers and host fallback |
| [Kernels](guides/kernels.md) | Feature requirements, matrix acceleration and profiling |

## Architecture

- [GPU routing](guides/gpu-routing.md) and [comparison with Basalt](guides/basalt-comparison.md)
- [Context planning](guides/context.md), [continuous batching](guides/continuous.md) and [elastic expert pools](guides/elastic-serving.md)
- [Host KV storage](guides/host-kv.md) and [KV migration](guides/kv-migration.md)

## Development and evidence

- [Build, test and navigate the project](guides/development.md)
- [Benchmarks by hardware and topic](benchmarks/README.md)
- [Reproduce earlier comparisons](guides/measurements.md)

Run commands from the repository root unless a guide specifies another directory. The benchmark reports record individual experiments. Defaults and available flags may have changed since those runs.
