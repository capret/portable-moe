"""Check matched Qwen4 prompt trials and report cold and warm medians."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(paths, destination, *, routing=False, delta=False, reads=False, overlap=False, pipeline=False):
    overlap = overlap or pipeline
    if overlap:
        control, candidate = ("direct" if pipeline else "serial"), "overlap"
    elif reads:
        control, candidate = "direct", "ahead"
    elif delta:
        control, candidate = "shared", "private"
    elif routing:
        control, candidate = "host", "gpu"
    else:
        control, candidate = "baseline", "grouped"
    records, outputs, pairs = [], {}, defaultdict(dict)
    rates = defaultdict(lambda: defaultdict(list))
    config = None
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                report = row["report"]
                case, variant = row["case"], row["variant"]
                pos = row["draft"], case, row["warm"]
                key = *pos, row["round"], row["profile"]
                if variant not in (control, candidate) or variant in pairs[key]:
                    raise ValueError(f"unexpected or duplicate {variant} in {key}")
                settings = (row["adapter"], row["slots"], report["cache_layout"],
                            report["cache_policy"], report["prefill_kernel"], report["expert_kernel"])
                config = config or settings
                if settings != config or report["cached"] or report["cancelled"]:
                    raise ValueError(f"settings, cancellation or prefix mismatch in {key}")
                output = report["tokens"], report["eos"]
                if not row["exact"] or outputs.setdefault(case, output) != output:
                    raise ValueError(f"token mismatch in {key}")
                if bool(row["draft"]) != report["neural_draft"]:
                    raise ValueError(f"wrong draft mode in {key}")
                if delta or reads or overlap:
                    # Changing one kernel must preserve the other work on the
                    # prompt and the generated sequence, including DFlash.
                    fields = ("processed", "prefill_route_readbacks", "prefill_readback_bytes",
                              "gpu_prompt_rows", "expert_matrix_rows", "expert_matrix_tiles",
                              "expert_matrix_pairs", "misses", "decode_misses",
                              "draft_calls", "accepted", "decode_rows")
                    if reads or overlap:
                        fields += ("delta_prompt_tokens", "prefill_gpu_fills",
                                   "gpu_prompt_batches", "verify_window", "draft_vocab")
                    if overlap:
                        count = report["interleaved_fills"]
                        if not 0 <= count <= report["prefill_gpu_fills"] or (variant == control and count):
                            raise ValueError(f"invalid interleaved fill count in {key}")
                        if variant == candidate and not row["warm"] and report["processed"] >= 512 and not count:
                            raise ValueError(f"no interleaved fills in cold run {key}")
                    pairs[key][variant] = tuple(report[k] for k in fields)
                elif routing:
                    # Only the scheduling location changes. Both paths must
                    # select the same amount of matrix work and cache fills.
                    fills = report["misses"] - report["decode_misses"]
                    waits = report["prefill_route_readbacks"]
                    if variant == "gpu":
                        if waits or report["prefill_gpu_fills"] != fills:
                            raise ValueError(f"unexpected host fallback or fill count in {key}")
                    elif not waits or report["gpu_prompt_batches"]:
                        raise ValueError(f"missing host control in {key}")
                    pairs[key][variant] = (report["processed"], fills, report["expert_matrix_rows"],
                                           report["expert_matrix_tiles"], report["expert_matrix_pairs"])
                else:
                    # The earlier matrix kernel had a scalar fallback for padded waves.
                    fields = ("processed", "prefill_route_readbacks", "prefill_readback_bytes")
                    pairs[key][variant] = tuple(report[k] for k in fields)
                speed = report["prefill_per_second"]
                phase = "profile" if row["profile"] else "timed" if row["round"] else "warmup"
                if phase == "timed":
                    rates[pos][variant].append(speed)
                p = (report.get("profile") or {}).get("prefill", {})
                records.append(dict(draft=row["draft"], case=case, slots=row["slots"] * 40,
                                    variant=variant, warm=row["warm"], phase=phase,
                                    round=row["round"], input=report["processed"],
                                    output=len(report["tokens"]), exact=row["exact"],
                                    prefill_ms=round(report["prefill_ms"], 3),
                                    prefill_tps=round(speed, 3), decode_ms=round(report["decode_ms"], 3),
                                    matrix_rows=report["expert_matrix_rows"],
                                    tiles=report["expert_matrix_tiles"], tile_pairs=report["expert_matrix_pairs"],
                                    waits=report["prefill_route_readbacks"],
                                    prompt_upload_bytes=p.get("uploaded_bytes"),
                                    gpu_expert_ms=(p.get("gpu") or {}).get("routed_experts_ms")))
                if delta or reads or overlap:
                    records[-1].update(readback_bytes=report["prefill_readback_bytes"],
                                       prefill_fills=report["misses"] - report["decode_misses"],
                                       decode_fills=report["decode_misses"],
                                       decode_tps=round(report["decode_per_second"], 3),
                                       gpu_recurrent_ms=(p.get("gpu") or {}).get("recurrent_ms"))
                    if overlap:
                        records[-1].update(interleaved_fills=count)
                elif routing:
                    records[-1].update(fills=fills, readback_bytes=report["prefill_readback_bytes"],
                                       progress_waits=p.get("prompt_fences"),
                                       result_readbacks=p.get("result_readbacks"),
                                       routing_ms=p.get("routing_ms"))
    if not rates:
        raise ValueError("no timed trials")
    for key, variants in pairs.items():
        if len(variants) != 2 or variants[control] != variants[candidate]:
            raise ValueError(f"incomplete pair or different routing work in {key}")
    for pos, variants in rates.items():
        old, new = (median(variants[k]) for k in (control, candidate))
        print(*pos, len(variants[control]), f"{old:.2f} -> {new:.2f} ({new / old - 1:+.1%})")
    with destination.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--routing", action="store_true", help="compare host and GPU matrix routing")
    modes.add_argument("--delta", action="store_true", help="compare shared and private DeltaNet state")
    modes.add_argument("--reads", action="store_true", help="compare direct and read-ahead expert matrices")
    modes.add_argument("--overlap", action="store_true", help="compare serial and interleaved prompt transfers")
    modes.add_argument("--pipeline", action="store_true", help="compare direct matrices and both optimizations")
    args = parser.parse_args()
    summarize(args.files, args.csv, routing=args.routing, delta=args.delta, reads=args.reads,
              overlap=args.overlap, pipeline=args.pipeline)
