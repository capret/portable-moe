"""Compare the Qwen4 adaptive_verification benchmark on one adapter."""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


POLICIES = (8, 16, "auto")
CASES = [(task, n, vocab) for task in ("count", "prose")
         for n, vocab in ((2, "reduced"), (4, "reduced"), (8, "reduced"), (8, "full"))]


def read_trials(lines):
    """Accept saved JSONL or one complete cargo test --nocapture log."""
    groups = defaultdict(dict)
    for line in lines:
        line = line.strip().removeprefix("wide ")
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        case = r["workload"], r["slots"], r["vocab"]
        key = r["rows"], r["trial"]
        if case not in CASES or key[0] not in POLICIES or key[1] not in range(4):
            raise ValueError(f"unexpected run {case} {key}")
        if key in groups[case]:
            raise ValueError(f"duplicate run {case} {key}")
        ms = r["ms"]
        if (not math.isfinite(ms) or ms <= 0 or r["tokens"] <= 0
                or not math.isclose(r["tokens"] * 1000 / ms, r["tokens_per_second"])
                or (key[0] == "auto") != isinstance(r["adaptive"], dict)):
            raise ValueError(f"invalid measurement {case} {key}")
        groups[case][key] = r
    for case in CASES:
        results = groups[case]
        if len(results) != 4 * len(POLICIES):
            raise ValueError(f"incomplete comparison {case}")
        if len({r["tokens"] for r in results.values()}) != 1:
            raise ValueError(f"output counts differ {case}")
    return groups


def summarize(groups):
    for case in CASES:
        runs = groups[case]
        narrow, wide, auto = [
            median(runs[rows, trial]["tokens_per_second"] for trial in range(1, 4))
            for rows in POLICIES
        ]
        stats = [runs["auto", i]["adaptive"] for i in range(1, 4)]
        yield (*case, round(narrow, 2), round(wide, 2), round(auto, 2),
               round((auto / narrow - 1) * 100, 2),
               sum(r["probes"] for r in stats), sum(r["promotions"] for r in stats),
               sum(r["fallbacks"] for r in stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL or UTF-8 cargo test log")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig") as f:
        groups = read_trials(f)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["workload", "chats", "vocab", "tps_8", "tps_16", "tps_auto",
                  "auto_vs_8_percent", "probes", "promotions", "fallbacks"])
    out.writerows(summarize(groups))


if __name__ == "__main__":
    main()
