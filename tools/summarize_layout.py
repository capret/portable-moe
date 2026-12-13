"""Check direct Qwen4 layout trials and summarize payload and decode speed."""
import argparse
import csv
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from fit_cache import LAYERS, SLOTS, TRAIN, fit, load

EXPERT_BYTES = 1_277_952
VARIANTS = ("previous", "tuned")


def trials(path, rounds, curves, old):
    layouts = {"previous": tuple(old[i] for i in range(LAYERS)), "tuned": fit(curves, old)}
    predicted = {k: sum(c[i, cap] for i, cap in enumerate(layouts["tuned"]))
                 for k, c in curves.items()}
    outputs, work, misses, records = {}, {}, {}, {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            x = json.loads(line)
            case, draft, v, i = x["case"], x["draft"], x["variant"], x["round"]
            key = case, draft, v, i
            r = x["report"]
            if key in records or (case, draft) not in curves or v not in layouts:
                raise ValueError(f"unexpected or duplicate trial {key}")
            if (tuple(x["capacity"]) != layouts[v] or sum(x["capacity"]) != LAYERS * SLOTS
                    or x["bytes"] != LAYERS * SLOTS * EXPERT_BYTES):
                raise ValueError(f"layout or budget mismatch in {key}")
            settings = (r["cache_layout"], r["cache_policy"], r["prefill_kernel"],
                        r["expert_kernel"], r["verify_window"], r["draft_vocab"])
            if (settings != ("profiled", "adaptive", "f16", "matrix", "adaptive", "full")
                    or r["cached"] or r["cancelled"] or not r["short_windows"]
                    or r["neural_draft"] != bool(draft) or r["decode_route_readbacks"]):
                raise ValueError(f"engine settings changed in {key}")
            answer = r["tokens"], r["eos"]
            if outputs.setdefault(case, answer) != answer:
                raise ValueError(f"output changed in {key}")
            advances = len(r["tokens"]) + int(r["eos"]) - 1
            n = r["decode_misses"]
            prefill = r["misses"] - n
            counts = r["decode_windows"]
            workload = (r["prompt_tokens"], prefill, r["proposed"], r["accepted"],
                        counts, r["recorded_ahead"], r["draft_calls"])
            if (work.setdefault((case, draft), workload) != workload or len(counts) != 8
                    or advances != sum(counts) + r["accepted"]
                    or sum((w+1)*c for w, c in enumerate(counts)) != r["decode_rows"]):
                raise ValueError(f"workload mismatch in {key}")
            if (n != misses.setdefault((case, draft, v), n)
                    or (v == "tuned" and n != predicted[case, draft])
                    or r["decode_uploaded_bytes"] != n * EXPERT_BYTES
                    or r["uploaded_bytes"] != r["misses"] * EXPERT_BYTES):
                raise ValueError(f"expert transfer mismatch in {key}")
            elapsed = r["decode_ms"] + x["tail_ms"]
            if (not all(isfinite(t) and t >= 0 for t in
                        (r["decode_ms"], x["tail_ms"], r["prefill_ms"], x["wall_ms"]))
                    or elapsed <= 0 or x["wall_ms"] < elapsed + r["prefill_ms"]):
                raise ValueError(f"invalid timing in {key}")
            records[key] = dict(case=case, held_out=case not in TRAIN, draft=draft, variant=v,
                                round=i, prompt=r["prompt_tokens"], output=len(r["tokens"]),
                                eos=r["eos"], proposed=r["proposed"], accepted=r["accepted"],
                                prefill_misses=prefill, decode_misses=n, bytes=n*EXPERT_BYTES,
                                advances=advances, decode_ms=r["decode_ms"], tail_ms=x["tail_ms"],
                                settled_tps=1000*advances/elapsed, wall_ms=x["wall_ms"])
    expected = {(c, d, v, i) for c, d in curves for v in VARIANTS for i in range(rounds+1)}
    if set(records) != expected:
        raise ValueError("incomplete trials or unexpected rounds")
    return list(records.values())


def summarize(rows):
    timed = defaultdict(list)
    for r in rows:
        if r["round"] > 0:
            timed[r["case"], r["draft"], r["variant"]].append(r)
    for draft in (7, 0):
        for case in dict.fromkeys(k[0] for k in timed):
            a, b = (timed[case, draft, v] for v in VARIANTS)
            rates = [median(r["settled_tps"] for r in g) for g in (a, b)]
            print(f"{case} draft {draft} misses {a[0]['decode_misses']} -> {b[0]['decode_misses']}, "
                  f"{rates[0]:.2f} -> {rates[1]:.2f} tok/s")
        for held in (None, True):
            for v in VARIANTS:
                group = [r for (c, d, name), g in timed.items() for r in g
                         if d == draft and v == name and held in (None, r["held_out"])]
                if group:
                    rate = 1000*sum(r["advances"] for r in group) / sum(
                        r["decode_ms"] + r["tail_ms"] for r in group)
                    print("held out" if held else "all", draft, v,
                          sum(r["bytes"] for r in group), "bytes", round(rate, 2), "tok/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("curves", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("at least one timed round required")
    rows = trials(args.file, args.rounds, *load(args.curves))
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    summarize(rows)


if __name__ == "__main__":
    main()
