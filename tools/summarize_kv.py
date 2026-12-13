"""Summarize paired native matched_kv_storage reports as CSV."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys


CASES = ("primes", "log", "retrieval", "continuation")
MATCH = ("prompt_tokens", "processed", "cached", "cache_layout", "cache_policy",
         "expert_kernel", "prefill_kernel", "short_windows", "draft_vocab", "verify_window")


def load(path, precision):
    rows = {}
    with path.open(encoding="utf-8") as src:
        for line in src:
            data = json.loads(line)
            key = (data["case"], data["draft"], data["round"])
            report = data["report"]
            if key in rows or report["kv_cache"] != precision or report["cancelled"]:
                raise ValueError(f"{path}: duplicate or invalid {key}")
            # Older paired reports did not record slot counts.
            rows[key] = ((data["adapter"], data.get("expert_slots")), report)
    expected = {(case, draft, trial) for case in CASES
                for draft in (0, 7) for trial in range(3)}
    if rows.keys() != expected:
        raise ValueError(f"{path}: missing or unexpected cases {rows.keys() ^ expected}")
    return rows


def expected_bytes(precision):
    # The fixture allocates 8,192 target positions and five 2,056-row draft rings.
    target = {"f32": 4096, "f16": 2048, "int8": 1024 + 16 * 4}
    ring = 512 * (4 if precision == "f32" else 2)
    return 8192 * 10 * target[precision] + 5 * 2056 * ring


def summarize(first, second, modes=("f32", "f16")):
    for case in CASES:
        for draft in (0, 7):
            pairs = []
            for trial in range(3):
                key = (case, draft, trial)
                config_a, a = first[key]
                config_b, b = second[key]
                if config_a != config_b or any(a[field] != b[field] for field in MATCH):
                    raise ValueError(f"unmatched workload {key}")
                if any(report["kv_bytes_per_session"] != expected_bytes(mode)
                       for report, mode in zip((a, b), modes)):
                    raise ValueError(f"unexpected KV payload {key}")
                pairs.append((a, b))
            matches = sum(a["tokens"] == b["tokens"] and a["eos"] == b["eos"]
                          for a, b in pairs)
            result = {"case": case, "draft": draft, "matching_outputs": matches,
                      "rounds": len(pairs)}
            for field, label in (("prefill_ms", "prefill_ms"), ("decode_per_second", "decode_tps")):
                for idx, mode in enumerate(modes):
                    result[f"{mode}_{label}"] = round(median(p[idx][field] for p in pairs), 2)
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--int8", action="store_true", help="compare f16 with int8 instead of f32 with f16")
    args = parser.parse_args()
    modes = ("f16", "int8") if args.int8 else ("f32", "f16")
    results = list(summarize(load(args.baseline, modes[0]), load(args.candidate, modes[1]), modes))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
