"""Validate complete first-request runs and generate the comparison tables."""
import argparse
import csv
import math
from pathlib import Path

from bench_cold import CASES, LENGTHS, LOOKUP_POSITIONS, digest, messages

LABELS = {
    "native": "portable-moe (greedy)",
    "dflash": "portable-moe (DFlash 2)",
    "llama": "llama.cpp",
    "llama-vk": "llama.cpp (Vulkan)",
    "basalt": "Basalt (NVFP4)",
}
HEADINGS = ["JSON", "Chat", "Prose", "25K", "50K", "100K", "200K"]
CONTROLS = {"llama", "llama-vk", "basalt"}


def reference_trials(rows, engines):
    """Retain whole control runs, including failures. Never select by speed."""
    selected = [r for r in rows if r["engine"] in engines]
    missing = engines.difference(r["engine"] for r in selected)
    if missing:
        raise ValueError("missing reference engines: " + ", ".join(sorted(missing)))
    return selected


def validate(rows, lookup_percent=50):
    trials = {}
    message_hashes = {case: digest(messages(case, lookup_percent)) for case in CASES}
    for row in rows:
        case, engine = row["case"], row["engine"]
        key = (case, engine)
        if case not in CASES or engine not in LABELS or key in trials:
            raise ValueError(f"unexpected or duplicate trial {key}")
        if row["messages_sha256"] != message_hashes[case]:
            raise ValueError(f"message mismatch {key}")
        n, m = int(row["prompt"]), int(row["output"])
        first, last = float(row["ttft_s"]), float(row["last_s"])
        if (n < 1 or m < 2 or n + m > int(row["context"]) or not 0 < first < last
                or not math.isfinite(last) or row["check"] not in ("True", "False")):
            raise ValueError(f"invalid counts, timing or check {key}")
        if case in LENGTHS and abs(n - LENGTHS[case]) > 512:
            raise ValueError(f"incorrect long prompt {key}")
        for metric, expected in (("prefill_tps", n / first), ("decode_tps", (m - 1) / (last - first))):
            if not math.isclose(float(row[metric]), expected, rel_tol=0.0001, abs_tol=0.001):
                raise ValueError(f"inconsistent {metric} {key}")
        trials[key] = row
    engines = [e for e in LABELS if any(k[1] == e for k in trials)]
    if not engines:
        raise ValueError("empty run")
    if len({r["kv"] for r in trials.values()}) != 1:
        raise ValueError("mixed KV settings across trials")
    result = []
    for case in CASES:
        group = [trials[case, e] for e in engines if (case, e) in trials]
        if len(group) != len(engines):
            raise ValueError(f"incomplete case {case}")
        if len({(r["context"], r["kv"]) for r in group}) != 1:
            raise ValueError(f"mismatched context or KV format {case}")
        gguf = [r for r in group if r["engine"] != "basalt"]
        if gguf and (not gguf[0]["prompt_sha256"] or
                     len({(r["prompt"], r["prompt_sha256"]) for r in gguf}) != 1):
            raise ValueError(f"GGUF inputs differ {case}")
        targets = [r for r in gguf if r["engine"] in ("native", "dflash")]
        if len(targets) == 2:
            signatures = {(r["output"], r["output_sha256"], r["text_sha256"], r["check"])
                          for r in targets}
            if len(signatures) != 1 or not targets[0]["output_sha256"] or not targets[0]["text_sha256"]:
                raise ValueError(f"greedy and speculative outputs differ {case}")
        result.extend(group)
    return result


def tables(rows):
    for title, field, precision in [
        ("Decode tokens per second", "decode_tps", 1),
        ("Prefill tokens per second", "prefill_tps", 0),
        ("Time to first token in seconds", "ttft_s", 3),
        ("Time to last token in seconds", "last_s", 3),
        ("Output tokens", "output", 0),
    ]:
        print(f"### {title}\n")
        print("| Engine | " + " | ".join(HEADINGS) + " |")
        print("| --- |" + " ---: |" * len(CASES))
        for engine, label in LABELS.items():
            cells = []
            for row in rows:
                if row["engine"] == engine:
                    mark = "" if row["check"] == "True" else " (!)"
                    cells.append(f"{float(row[field]):,.{precision}f}{mark}")
            if cells:
                print(f"| {label} | " + " | ".join(cells) + " |")
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="one or more metrics.csv files")
    parser.add_argument("--csv", type=Path, help="write the validated, combined rows")
    parser.add_argument("--lookup-percent", type=int, choices=LOOKUP_POSITIONS, default=50,
                        help="expected key position used by bench_cold.py (default 50)")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--llama-from", type=Path,
                          help="reuse only the llama.cpp rows of a separate matched GGUF run")
    controls.add_argument("--controls-from", type=Path,
                          help="reuse both llama.cpp builds and Basalt from a matched run")
    args = parser.parse_args()
    rows = []
    for path in args.files:
        with path.open(encoding="utf8", newline="") as file:
            rows.extend(csv.DictReader(file))
    source = args.controls_from or args.llama_from
    if source:
        with source.open(encoding="utf8", newline="") as file:
            engines = CONTROLS if args.controls_from else {"llama"}
            rows.extend(reference_trials(csv.DictReader(file), engines))
    rows = validate(rows, args.lookup_percent)
    if args.csv:
        with args.csv.open("x", encoding="utf8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    if args.lookup_percent != 50:
        print(f"Lookup position at {args.lookup_percent}% of each numeric table.\n")
    tables(rows)


if __name__ == "__main__":
    main()
