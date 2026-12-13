"""Fit the larger Qwen4 profiled cache using synthetic prompt miss curves."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

TRAIN = ("primes", "log", "code", "json", "explain")
LAYERS = 40
SLOTS = 143
CAPS = range(96, 197, 4)


def load(path):
    curves = defaultdict(dict)
    old = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row["case"], int(row["draft"])
            i, cap, before = (int(row[k]) for k in ("layer", "capacity", "previous"))
            if old.setdefault(i, before) != before or (i, cap) in curves[key]:
                raise ValueError("inconsistent capacity or duplicate record")
            curves[key][i, cap] = int(row["misses"])
    expected = {(i, cap) for i in range(LAYERS) for cap in CAPS}
    if (any(set(c) != expected for c in curves.values())
            or sum(old.values()) != LAYERS * SLOTS
            or any((c, d) not in curves for c in TRAIN for d in (0, 7))):
        raise ValueError("incomplete traces or wrong slot budget")
    return curves, old


def fit(curves, old):
    """Minimize smoothed misses plus a penalty for moving slots."""
    chosen = [curves[c, d] for c in TRAIN for d in (7, 0)]
    dp = {0: (0, ())}
    low, high = CAPS[1], CAPS[-2]
    for i in range(LAYERS):
        costs = {}
        for cap in CAPS[1:-1]:
            # Weight the center twice. The integer objective is proportional
            # to smoothed misses + (cap - previous)**2 / 128 per layer.
            misses = sum(c[i, cap-4] + 2*c[i, cap] + c[i, cap+4] for c in chosen)
            costs[cap] = 32 * misses + (cap - old[i]) ** 2
        left = LAYERS - 1 - i
        nxt = {}
        for used, (score, plan) in dp.items():
            for cap, cost in costs.items():
                total = used + cap
                if not left * low <= LAYERS * SLOTS - total <= left * high:
                    continue
                if total not in nxt or score + cost < nxt[total][0]:
                    nxt[total] = score + cost, plan + (cap,)
        dp = nxt
    return dp[LAYERS * SLOTS][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curves", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    curves, old = load(args.curves)
    plan = fit(curves, old)
    print("Fitted slots", list(plan))
    for (case, draft), curve in curves.items():
        label = "fit" if case in TRAIN else "held out"
        print(case, draft, label, sum(curve[i, cap] for i, cap in enumerate(plan)))
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as out:
            w = csv.writer(out, lineterminator="\n")
            w.writerow(("layer", "previous", "tuned"))
            w.writerows((i, old[i], n) for i, n in enumerate(plan))


if __name__ == "__main__":
    main()
