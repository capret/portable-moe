"""Compare Qwen4 bench_reference JSONL files. Each file is one server configuration."""
import argparse
import json
from pathlib import Path
from statistics import median

from bench_reference import CASES, PORTS, validate


def summarize(path):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    if not rows:
        raise ValueError(f"{path} has no trials")
    # The original bench_reference.py only supported llama.cpp. Old logs lack
    # launch metadata. Do not infer quantization or build from a model alias.
    config = rows[0].get("config")
    metadata = config if config is not None else {"engine": "llama.cpp", "draft": "off"}
    engine = metadata["engine"]
    if engine not in PORTS:
        raise ValueError(f"unknown engine {engine}")
    model = rows[0]["model"]
    trials = {case: {} for case in CASES}
    for row in rows:
        case, index = row["case"], row["round"]
        if row.get("config") != config or row["model"] != model:
            raise ValueError(f"{path} mixes server configurations")
        if case not in trials or index in trials[case]:
            raise ValueError(f"{path} has an unknown or duplicate trial {case} {index}")
        if not validate(case, row["result"], engine, metadata["draft"]):
            raise ValueError(f"{path} failed the answer check for {case} {index}")
        trials[case][index] = row["result"]["timings"]
    n = metadata.get("rounds", len(trials["primes"]))
    if n < 1 or any(set(group) != set(range(n)) for group in trials.values()):
        raise ValueError(f"{path} has incomplete or unexpected rounds")

    def span(counts):
        lo, hi = min(counts), max(counts)
        return str(lo) if lo == hi else f"{lo}–{hi}"

    for case, group in trials.items():
        ts = list(group.values())
        # Preserve each server's reported decode rate. The number of output
        # tokens can differ from the number timed, e.g. prefill produced one.
        yield [case, engine, metadata.get("build"), metadata.get("backend"), metadata.get("pack"),
               metadata.get("context"), metadata["draft"], n, span([t["prompt_n"] for t in ts]),
               span([t["predicted_n"] for t in ts]),
               f"{median(t['prompt_per_second'] for t in ts):.2f}",
               f"{median(t['predicted_per_second'] for t in ts):.2f}",
               f"{median(t['prompt_ms'] + t['predicted_ms'] for t in ts) / 1000:.3f}", path.stem]


def table(paths):
    rows = [row for path in paths for row in summarize(path)]
    header = ["Case", "Engine", "Build", "Backend", "Pack", "Context", "Draft", "Runs",
              "Prompt tokens", "Output tokens", "Prefill tok/s", "Decode tok/s", "Engine s", "Trial file"]
    lines = [header, ["---"] * 7 + ["---:"] * (len(header) - 8) + ["---"]]
    for case in CASES:
        lines.extend(row for row in rows if row[0] == case)

    def cell(value):
        return str(value if value is not None else "unknown").replace("|", r"\|").replace("\n", " ")

    return "\n".join("| " + " | ".join(map(cell, line)) + " |" for line in lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    print(table(args.files))
