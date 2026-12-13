"""Check paired DFlash vocabulary, verification or recovery trials and pool decode rates."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def baseline(axis):
    return "snapshot" if axis == "recovery" else "full"


def load_trials(path, axis="draft_vocab"):
    rows, targets, fixed_work = [], {}, {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            report = row.pop("report")
            case = row["case"]
            output = report["tokens"], report["eos"]
            if row["draft"] == 0:
                if row["round"] or case in targets:
                    raise ValueError(f"unexpected control for {case}")
                targets[case] = output
            if targets.get(case) != output or report["cancelled"] or not row["exact"]:
                raise ValueError(f"greedy mismatch for {case}, round {row['round']}")
            if report["cached"] or report["decode_route_readbacks"]:
                raise ValueError(f"unexpected prefix reuse or CPU routing for {case}")
            row["output_tokens"] = len(output[0])
            advances = max(0, len(output[0]) + int(output[1]) - 1)
            if advances != row["advances"]:
                raise ValueError(f"incorrect advance count for {case}")
            if axis in ("verify_window", "recovery"):
                if report["decode_rows"] != advances + report["proposed"] - report["accepted"]:
                    raise ValueError(f"inconsistent target rows for {case}")
                if report["verify_window"] == "full" and report["skipped_proposals"]:
                    raise ValueError(f"control skipped proposals for {case}")
            for key in (
                "eos", "prompt_tokens", "cached", "prefill_ms", "decode_ms",
                "decode_per_second", "draft_vocab", "draft_calls", "draft_reduced_calls",
                "draft_vocab_rows", "draft_ms", "accepted", "proposed", "state_repairs",
                "gpu_verify_batches", "gpu_verify_rows", "decode_route_readbacks",
                "decode_uploaded_bytes",
            ):
                if key in report:
                    row[key] = report[key]
            if axis == "recovery":
                commits, partial = report["state_commits"], report["state_repairs"]
                if commits != report["gpu_verify_batches"] or partial > commits or report["replays"]:
                    raise ValueError(f"inconsistent state counters for {case}")
                copies = (commits + partial) if row["recovery"] == "snapshot" else 0
                if row["checkpoint_bytes"] != 30 * 622592 * 4 * copies:
                    raise ValueError(f"incorrect checkpoint size for {case}")
                row["state_commits"] = commits
                row["settled_ms"] = report["decode_ms"] + row["tail_ms"]
                if row["draft"] == 7:
                    work = tuple(report[k] for k in (
                        "draft_calls", "accepted", "proposed", "decode_rows", "state_commits",
                        "state_repairs", "decode_uploaded_bytes", "skipped_proposals",
                    ))
                    if fixed_work.setdefault((case, row["round"]), work) != work:
                        raise ValueError(f"fixed mode workload changed for {case}, round {row['round']}")
            if axis in ("verify_window", "recovery"):
                for key in ("verify_window", "trimmed_blocks", "skipped_proposals", "decode_rows"):
                    row[key] = report[key]
                if report.get("profile"):
                    gpu = report["profile"]["decode"]["gpu"]
                    if not gpu:
                        raise ValueError("GPU timestamp data unavailable")
                    row.update({"gpu_" + key: value for key, value in gpu.items()})
            rows.append(row)
    if axis in ("verify_window", "recovery") and len({r["draft_vocab"] for r in rows if r["draft"]}) != 1:
        raise ValueError("verification trials require the same draft vocabulary")
    if axis == "recovery" and len({r["verify_window"] for r in rows if r["draft"]}) != 1:
        raise ValueError("recovery trials require the same verification window")
    variants = {r[axis] for r in rows if r["draft"]} - {baseline(axis)}
    rounds = max((r["round"] for r in rows), default=0)
    if len(variants) != 1 or not rounds or len({r["adapter"] for r in rows}) != 1:
        raise ValueError("expected a single paired experiment on one adapter")
    variant = variants.pop()
    pairs = Counter((r["case"], r["round"], r["draft"], r[axis])
                    for r in rows if r["draft"])
    expected = Counter((case, i, draft, vocab) for case in targets
                       for i in range(rounds + 1) for draft in (7, "auto")
                       for vocab in (baseline(axis), variant))
    if pairs != expected:
        raise ValueError("missing or duplicate trials")
    return rows, variant


def summarize(rows, variant, axis="draft_vocab"):
    measured = [r for r in rows if r["round"] > 0]
    control = baseline(axis)
    elapsed = "settled_ms" if axis == "recovery" else "decode_ms"
    print(f"{rows[0]['adapter']} | {len(measured)} measured | paired with {variant}")
    for mode in (7, "auto"):
        print(f"Draft {mode} | {control} tok/s | {variant} tok/s | change")
        group = [r for r in measured if r["draft"] == mode]
        for case in [*dict.fromkeys(r["case"] for r in group), None]:
            rates = []
            for setting in (control, variant):
                sample = [r for r in group if r[axis] == setting
                          and (case is None or r["case"] == case)]
                rates.append(1000 * sum(r["advances"] for r in sample)
                             / sum(r[elapsed] for r in sample))
            full, other = rates
            print(f"{case or 'Pooled'} | {full:.2f} | {other:.2f} | {other / full - 1:+.1%}")
        for setting in (control, variant):
            totals = Counter()
            for r in group:
                if r[axis] == setting:
                    for k in ("draft_calls", "draft_ms", "accepted", "proposed",
                              "prefill_ms", elapsed, "decode_rows", "decode_uploaded_bytes",
                              "skipped_proposals", "trimmed_blocks", "checkpoint_bytes",
                              "state_commits", "state_repairs"):
                        totals[k] += r.get(k, 0)
            calls = totals["draft_calls"]
            ms = totals["draft_ms"] / calls if calls else 0
            seconds = (totals["prefill_ms"] + totals[elapsed]) / 1000
            print(f"{setting} | {ms:.3f} ms/call | {calls} calls | "
                  f"{totals['accepted']}/{totals['proposed']} accepted | "
                  f"{seconds:.2f} s prefill + decode")
            if axis == "recovery":
                print(f"  {totals['state_commits']} commits | {totals['state_repairs']} partial | "
                      f"{totals['checkpoint_bytes'] / 2**30:.2f} GiB checkpoint copies")
            if axis in ("verify_window", "recovery"):
                print(f"  {totals['decode_rows']} target rows | "
                      f"{totals['decode_uploaded_bytes'] / 2**30:.2f} GiB uploaded | "
                      f"{totals['skipped_proposals']} skipped across "
                      f"{totals['trimmed_blocks']} shortened blocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--window", action="store_true", help="compare verification windows")
    choices.add_argument("--recovery", action="store_true", help="compare snapshots and update journals")
    parser.add_argument("--csv", type=Path, help="new CSV for counters and timings")
    args = parser.parse_args()
    axis = "recovery" if args.recovery else "verify_window" if args.window else "draft_vocab"
    trials, comparison = load_trials(args.input, axis)
    summarize(trials, comparison, axis)
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=trials[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(trials)
