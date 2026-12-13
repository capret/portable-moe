# Benchmark data

The CSV files retain individual trials, including warm-ups and slower experiments where the corresponding report specifies them. See the [benchmark index](../README.md) for hardware, settings and interpretation.

- Keep each dataset beside its dated or hardware-specific report in this directory tree. Link the report to the CSV and record the command used to generate it.
- Compare runs only when model, precision, prompt, output, caching and timing boundaries agree. A row may describe a kernel, a request or an entire batch.
- Store full request logs, private prompts, model files and executables locally under `artifacts/`. Publish only reviewed measurements.
