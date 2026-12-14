"""Validate and summarize matched native Qwen4 decode trials."""
import argparse
import csv
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median


def dispatch_savings(row, batches, fused):
    # Older trial logs predate projection fusion even on subgroup-capable adapters.
    projected = row.get("projection_fusion", False)
    if "projection_fusion" in row and projected is not (fused and row["subgroups"]):
        raise ValueError("projection fusion disagrees with the decode plan")
    if not fused:
        return 0
    per_pass = 40 * 4
    if projected:
        per_pass += 40 * 2 + 30 * 2
    return batches * per_pass


def check_recording(row, counts, gpu, wall_min, key):
    r = row["report"]
    inline_trial = row.get("compare_inline", False)
    ahead = (row.get("kernels", False) or row.get("blocks", False)
             or inline_trial or row["variant"] == "combined")
    inline = inline_trial and row["variant"] == "combined"
    prepared, hits = r["prepared_buffers"], r["recorded_ahead"]
    commits = r.get("inline_commits", 0)
    prepare_ms, wall = r["prepare_ms"], row["wall_ms"]
    if (row["ahead"] != ahead or row.get("inline", False) != inline
            or any(type(v) is not int or v < 0 for v in (prepared, hits, commits))
            or not isfinite(prepare_ms) or not 0 <= prepare_ms <= r["decode_ms"]
            or not isfinite(wall) or wall < wall_min
            or (prepared == 0 and prepare_ms != 0)):
        raise ValueError(f"invalid command recording metrics in {key}")

    # The original interpolation is exact up to 96 slots on average.
    # Larger profiles, including historical ones, always fit eight rows.
    slots = row["slots"]
    if r["cache_layout"] != "profiled" or not 64 <= slots <= 256:
        raise ValueError(f"unexpected bank layout in {key}")
    minimum, remainder = divmod((256 - 44) * (slots - 64), 256 - 64)
    capacity = 44 + minimum
    widths = {0}
    if ahead and row["gpu_layers"] == 40 and not gpu:
        widths = {8} if slots > 96 else {capacity // 8, (capacity + bool(remainder)) // 8}
    # A direct width has one cold recording per request. Widths
    # requiring multiple waves never use the prepared path.
    eligible = {(sum(counts[:w]), sum(max(n - 1, 0) for n in counts[:w]),
                 sum(counts[1:w]) if inline else 0) for w in widths}
    if (prepared, hits, commits) not in eligible:
        raise ValueError(f"invalid command buffer reuse or commit count in {key}")
    return dict(prepared_buffers=prepared, recorded_ahead=hits, inline_commits=commits,
                prepare_ms=prepare_ms, wall_ms=wall)


def check_kernels(row, key):
    flags = {name: row[name] for name in ("rank", "moves", "greedy")}
    expected = {
        "original": set(),
        "combined": set(flags),
        "selected": {"rank", "greedy"},
    }.get(row["variant"], {row["variant"]})
    if (row.get("compare_inline") or row.get("inline") or not row.get("ahead")
            or any(active is not (name in expected) for name, active in flags.items())):
        raise ValueError(f"kernel selection changed in {key}")
    return flags


def check_blocks(row, key):
    # Hold the previously selected ranking and one-token kernels fixed.
    prior = check_kernels({**row, "variant": "selected"}, key)
    variant = row["variant"]
    packed = row.get("compare_packed", False)
    if (row["hyper"] is not (packed or variant in ("hyper", "combined"))
            or row["dense"] is not (packed or variant in ("dense", "combined"))
            or row.get("packed_q8", False) is not (packed and variant == "combined")
            or type(row["subgroups"]) is not bool):
        raise ValueError(f"invalid projection selection in {key}")
    if packed:
        prior["packed_q8"] = row["packed_q8"]
    return dict(**prior, hyper=row["hyper"], dense=row["dense"],
                subgroups=row["subgroups"], draft_ms=row["report"]["draft_ms"])


def load_trials(path, cases, rounds, isolate, schedule=False, recording=False,
                kernels=False, blocks=False, packed=False):
    if sum((schedule, recording, kernels, blocks, packed)) > 1:
        raise ValueError("choose a single comparison")
    if packed and isolate:
        raise ValueError("packed Q8 trials require a two-way comparison")
    blocks = blocks or packed
    if recording and (schedule or isolate):
        raise ValueError("recording trials require a separate two-way comparison")
    variants = ["original", "selected" if kernels and not isolate else "combined"]
    if isolate and blocks:
        variants.extend(["hyper", "dense"])
    elif isolate and kernels:
        variants.extend(["rank", "moves", "greedy"])
    elif isolate:
        variants.extend(["fusion", "grouped"] if schedule else ["projection", "delta"])
    records, seen, outputs, work = [], set(), {}, {}
    distributions = {}
    config = None
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            case = row["case"]
            if cases and case not in cases:
                continue
            r, variant, i = row["report"], row["variant"], row["round"]
            key = case, variant, i
            if key in seen or variant not in variants or i not in range(rounds + 2):
                raise ValueError(f"unexpected or duplicate trial {key}")
            seen.add(key)
            profile = i == rounds + 1
            if profile != row["profile"] or profile != bool(r.get("profile")):
                raise ValueError(f"unexpected profiling state in {key}")
            # The first capture predates this field and hardcoded all 40 banks.
            layers = row.get("gpu_layers", 40)
            experts = row.get("compare_experts", False)
            if row.get("schedule", False) != schedule:
                raise ValueError(f"check --schedule for {key}")
            if row.get("recording", False) != recording:
                raise ValueError(f"check --recording for {key}")
            if row.get("kernels", False) != kernels:
                raise ValueError(f"check --kernels for {key}")
            if row.get("compare_packed", False) is not packed:
                raise ValueError(f"check --packed for {key}")
            if row.get("blocks", False) != blocks:
                raise ValueError(f"check --blocks for {key}")
            settings = (row["adapter"], row["slots"], layers, row["draft"], r["cache_layout"],
                        r["cache_policy"], r["prefill_kernel"], r["expert_kernel"],
                        r["draft_vocab"], r["verify_window"], experts, row.get("compare_inline", False),
                        row.get("subgroups"))
            config = config or settings
            if config != settings or r["cached"] or r["cancelled"]:
                raise ValueError(f"settings, cancellation or prefix mismatch in {key}")
            result = r["tokens"], r["eos"]
            if not row["exact"] or outputs.setdefault(case, result) != result:
                raise ValueError(f"token or EOS mismatch in {key}")
            advances = len(r["tokens"]) + int(r["eos"]) - 1
            counts = r["decode_windows"]
            extra = {}
            if experts:
                if isolate or not r["short_windows"] or row["fast_experts"] != (variant == "combined"):
                    raise ValueError(f"unexpected expert kernel in {key}")
                extra["fast_experts"] = row["fast_experts"]
                extra["routed_experts_ms"] = None
                if profile:
                    histogram = row["reuse"]
                    if len(histogram) != 8 or any(
                            len(bins) != 8 or any(bins[w:]) or any(type(v) is not int or v < 0 for v in bins)
                            or sum(i * v for i, v in enumerate(bins, 1)) != counts[w-1] * w * 40 * 8
                            for w, bins in enumerate(histogram, 1)):
                        raise ValueError(f"invalid expert reuse counts in {key}")
                    if row["draft"] != "auto" and distributions.setdefault(case, histogram) != histogram:
                        raise ValueError(f"expert reuse changed in {key}")
                    extra["routed_experts_ms"] = (r["profile"]["decode"].get("gpu") or {}).get("routed_experts_ms")
                # Each bin counts distinct layer/step/expert combinations.
                for j in range(8):
                    extra[f"used_{j+1}_times"] = sum(b[j] for b in row["reuse"]) if profile else None
            if (advances <= 0 or row["advances"] != advances or len(counts) != 8
                    or any(type(n) is not int or n < 0 for n in counts)
                    or sum(w * n for w, n in enumerate(counts, 1)) != r["decode_rows"]
                    or sum(counts[1:]) != r["state_commits"]
                    or sum(counts) + r["accepted"] != advances
                    or advances + r["proposed"] - r["accepted"] != r["decode_rows"]
                    or (layers == 40 and r["decode_route_readbacks"])):
                raise ValueError(f"invalid decode accounting in {key}")
            if row["draft"] != "auto":
                fields = ("prompt_tokens", "processed", "draft_calls", "proposed", "accepted",
                          "decode_windows", "misses", "decode_misses", "decode_route_readbacks")
                workload = tuple(r[k] for k in fields)
                if work.setdefault(case, workload) != workload:
                    raise ValueError(f"fixed-draft workload mismatch in {key}")
            prefill, decode, tail = r["prefill_ms"], r["decode_ms"], row["tail_ms"]
            if not all(isfinite(t) and t >= 0 for t in (prefill, decode, tail)) or decode <= 0:
                raise ValueError(f"invalid timing in {key}")
            gpu = (r["profile"]["decode"].get("gpu") or {}) if profile else {}
            if schedule or recording or kernels or blocks:
                fused = blocks or kernels or recording or variant in ("combined", "fusion")
                grouped = blocks or kernels or recording or variant in ("combined", "grouped")
                saved = r["saved_compute_passes"]
                expected_fusions = dispatch_savings(row, sum(counts), fused)
                per_batch = max(0, 4 * layers - 1) + 40 - layers
                max_saved = sum(counts) * per_batch if grouped and not gpu else 0
                if (experts or not r["short_windows"] or not row["fast_experts"]
                        or row["fused"] != fused or row["grouped"] != grouped
                        or r["fused_dispatches"] != expected_fusions or not 0 <= saved <= max_saved
                        or (max_saved and not saved and layers < 40)):
                    raise ValueError(f"unexpected decode schedule or counters in {key}")
                extra.update(fused_dispatches=expected_fusions, saved_compute_passes=saved,
                             routing_waits=r["decode_route_readbacks"],
                             shared_ms=gpu.get("shared_and_combine_ms"))
            if kernels or blocks:
                extra.update(check_blocks(row, key) if blocks else check_kernels(row, key))
                if r["decode_uploaded_bytes"] != r["decode_misses"] * 1_277_952:
                    raise ValueError(f"unexpected expert transfer size in {key}")
                extra.update(transfer_bytes=r["decode_uploaded_bytes"],
                             routed_experts_ms=gpu.get("routed_experts_ms"))
            if recording or kernels or blocks:
                extra.update(check_recording(row, counts, gpu, prefill + decode + tail, key))
                if layers == 40 and extra["prepared_buffers"] == sum(counts) and saved != max_saved:
                    raise ValueError(f"incorrect direct pass count in {key}")
            records.append({
                "case": case, "variant": variant, "round": i,
                "phase": "profile" if profile else ("timed" if i else "warmup"),
                "draft": row["draft"], "slots": row["slots"], "gpu_layers": layers,
                "prompt": r["prompt_tokens"], "output": len(r["tokens"]), "eos": r["eos"],
                "exact": row["exact"], "advances": advances, "proposed": r["proposed"],
                "accepted": r["accepted"], "decode_misses": r["decode_misses"],
                "decode_rows": r["decode_rows"],
                **{f"passes_{w}": n for w, n in enumerate(counts, 1)},
                "prefill_ms": prefill, "decode_ms": decode, "tail_ms": tail,
                "settled_tps": 1000 * advances / (decode + tail),
                "request_ms": prefill + decode + tail,
                **{k: gpu.get(k) for k in ("recurrent_ms", "mixing_and_router_ms", "head_ms")},
                **extra,
            })
    expected = {(c, v, i) for c in cases or outputs for v in variants for i in range(rounds + 2)}
    if not seen or seen != expected:
        raise ValueError(f"incomplete trials, missing {sorted(expected - seen)}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--cases", help="comma-separated list, default all recorded cases")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--isolate", action="store_true", help="require every single-change trial")
    parser.add_argument("--schedule", action="store_true", help="compare fusion and compute pass grouping")
    parser.add_argument("--recording", action="store_true", help="compare advance command recording")
    parser.add_argument("--kernels", action="store_true", help="compare direct routing and greedy DeltaNet")
    parser.add_argument("--blocks", action="store_true", help="compare short projection kernels")
    parser.add_argument("--packed", action="store_true", help="compare packed Q8 verification with the previous short-window kernels")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("at least one timed round is required")
    cases = set(args.cases.split(",")) if args.cases else None
    records = load_trials(args.file, cases, args.rounds, args.isolate, args.schedule,
                          args.recording, args.kernels, args.blocks, args.packed)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    groups = defaultdict(list)
    for row in records:
        if row["phase"] == "timed":
            groups[row["case"], row["variant"]].append(row)
    for (case, variant), rows in groups.items():
        rate = median(r["settled_tps"] for r in rows)
        base = median(r["settled_tps"] for r in groups[case, "original"])
        total = median(r["request_ms"] for r in rows)
        print(f"{case} {variant} {rate:.2f} tok/s ({rate / base - 1:+.2%}), {total:.2f} ms")


if __name__ == "__main__":
    main()
