"""Summarize bench_windows.ps1 trials and check replay parity across native runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from compare_engines import summarize


def collect(roots):
    references = {}
    for root in roots:
        files = sorted(root.glob("*/*.jsonl"))
        if not files:
            raise ValueError(f"No benchmark files in {root}")
        for path in files:
            # Includes the exact prompt, answer, cache, round and timing checks.
            list(summarize(path))
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                cfg, result = row["config"], row["result"]
                case, mode = row["case"], path.parent.name
                stats = result.get("native", {})
                timing = result["timings"]
                plan = cfg.get("cache_plan", {})
                runtime = result.get("cache_runtime") or {}
                if "adaptive" in plan:
                    check_budget(cfg, plan, runtime)
                signature = ""
                if cfg["engine"] == "native":
                    signature = check_native(cfg, case, mode, stats, references)
                yield dict(
                    run=root.name, mode=mode, engine=cfg["engine"], build=cfg["build"],
                    backend=cfg["backend"], context=cfg["context"], pack=cfg["pack"],
                    draft=cfg["draft"], case=case, trial=row["round"],
                    prompt=timing["prompt_n"], output=timing["predicted_n"], cached=0,
                    prefill_tps=round(timing["prompt_per_second"], 4),
                    decode_tps=round(timing["predicted_per_second"], 4),
                    prefill_ms=timing["prompt_ms"], decode_ms=timing["predicted_ms"],
                    engine_s=round((timing["prompt_ms"] + timing["predicted_ms"]) / 1000, 6),
                    elapsed_ms=result.get("elapsed_ms"), copied_bytes=runtime.get("copied_bytes"),
                    native_slots=plan.get("total_slots"), host_bank_bytes=plan.get("host_bank_bytes"),
                    resident_layers=plan.get("resident_layers"), prefill_fills=stats.get("prefill_gpu_fills"),
                    prefill_route_readbacks=stats.get("prefill_route_readbacks"),
                    decode_route_readbacks=stats.get("decode_route_readbacks"),
                    interleaved=stats.get("interleaved_fills"), decode_misses=stats.get("decode_misses"),
                    proposed=stats.get("proposed"), accepted=stats.get("accepted"),
                    native_token_sha256=signature, passed=True,
                    requested_slots=cfg.get("requested_slots"), reserve_mib=plan.get("reserve_mib"),
                    headroom_bytes=plan.get("headroom_bytes"), retries=plan.get("retries"),
                    expert_host_mib=plan.get("expert_host_mib"), gpu_route_layers=plan.get("gpu_route_layers"),
                    stream_cache_bytes=plan.get("stream_cache_bytes"),
                    **{k: runtime.get(k) for k in (
                        "active_slots", "stream_bytes", "stream_hits", "gguf_reads", "stream_evictions",
                        "checks", "unavailable", "last_free_bytes", "shrink_slots", "restored_slots",
                        "allocation_skips", "unmet_bytes")},
                )


def check_budget(cfg, plan, runtime):
    if plan["adaptive"] != (cfg.get("requested_slots") == "adaptive"):
        raise ValueError("wrong sizing mode")
    if plan["adaptive"] and not (runtime.get("checks") or runtime.get("unavailable")):
        raise ValueError("missing runtime budget checks")
    host = plan["expert_host_mib"]
    if host is not None and plan["host_bank_bytes"] + plan["stream_cache_bytes"] > host * 2**20:
        raise ValueError("expert host budget exceeded")
    if runtime["stream_bytes"] > plan["stream_cache_bytes"]:
        raise ValueError("stream cache budget exceeded")
    if cfg["max_running"] == 1 and not (
            runtime["active_slots"] == plan["total_slots"] - runtime["shrink_slots"] + runtime["restored_slots"]):
        raise ValueError("inconsistent active slot count")


def check_native(cfg, case, mode, stats, references):
    layout = {"resident": "resident", "resident-serial": "resident", "tiered": "tiered"}.get(mode, "profiled")
    overlap = mode in ("overlap", "resident", "tiered")
    if cfg["cache_layout"] != layout or cfg["overlap_transfers"] != overlap:
        raise ValueError(f"{mode} has unexpected settings")
    fills = stats["interleaved_fills"]
    if not 0 <= fills <= stats["prefill_gpu_fills"] or bool(fills) != (overlap and case == "log"):
        raise ValueError(f"{mode} {case} unexpected interleaved fills {fills}")
    if cfg["draft"] == "7" and not (stats["neural_draft"] and stats["proposed"] > 0):
        raise ValueError(f"{mode} {case} did not run DFlash")
    tokens = stats["tokens"]
    if not tokens or tokens != references.setdefault(case, tokens) or stats["cancelled"]:
        raise ValueError(f"{mode} {case} native token replay failed")
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def report(rows):
    groups = {}
    for row in rows:
        key = (row["run"], row["mode"], row["draft"], row["case"])
        groups.setdefault(key, []).append(row)
    print("run mode draft case n output prefill_tps decode_tps min_decode max_decode engine_s")
    for key, group in groups.items():
        def values(field):
            return [r[field] for r in group]
        output, decode = values("output"), values("decode_tps")
        print(*key, len(group), f"{min(output)}-{max(output)}",
              f"{median(values('prefill_tps')):.2f}", f"{median(decode):.2f}",
              f"{min(decode):.2f}", f"{max(decode):.2f}", f"{median(values('engine_s')):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    trials = list(collect(args.runs))
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(trials[0]))
            writer.writeheader()
            writer.writerows(trials)
    report(trials)
