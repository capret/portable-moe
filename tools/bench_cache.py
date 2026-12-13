"""Sweep native Qwen4 expert cache budgets, checking every generated token."""
import argparse
import csv
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
import time
from urllib.error import URLError

from bench_reference import CASES, read_json, validate
from smoke_qwen import native_generate


@contextmanager
def engine(args, slots, reserve):
    # Start a clean process for each cache size. Only stop our own child.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    cmd = [str(args.exe.resolve()), "console", "--native", "--port", str(port),
           "--gpu-route-layers", "40", "--cache-policy", "adaptive",
           "--cache-layout", "profiled", "--prefill-kernel", "f16",
           "--prefill-routing", "auto", "--expert-kernel", "matrix",
           "--verify-window", "adaptive", "--slots", slots]
    if slots == "auto":
        cmd.extend(["--vram-reserve-mib", str(reserve)])
    print("Starting", " ".join(cmd), flush=True)
    with subprocess.Popen(cmd, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError(f"engine exited with {child.returncode}")
                time.sleep(0.5)
                try:
                    state = read_json(base + "/api/state")
                except URLError:
                    continue
                if state["engine"]["error"]:
                    raise RuntimeError(state["engine"]["error"])
                if state["engine"]["running"]:
                    plan = state["native"]["cache_plan"]
                    if sum(l["capacity"] for l in state["native"]["layers"]) != plan["total_slots"]:
                        raise RuntimeError("cache plan and layer capacities differ")
                    if slots == "auto" and (plan["reserve_mib"] != reserve or
                                            plan["headroom_bytes"] < reserve * 2**20):
                        raise RuntimeError("auto cache did not preserve the requested reserve")
                    if slots != "auto" and plan["total_slots"] != 40 * int(slots):
                        raise RuntimeError("fixed cache size changed")
                    print(json.dumps(plan), flush=True)
                    yield base, state["upstream"]["model"], plan
                    return
            raise TimeoutError("native load exceeded 180 seconds")
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=20)


def sweep(args):
    args.output.mkdir(parents=True, exist_ok=False)
    controls = {}
    mismatches = 0
    with (args.output / "raw.jsonl").open("x", encoding="utf-8") as raw, (
        args.output / "trials.csv"
    ).open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["requested", "reserve_mib", "slots", "pool_mib", "retries", "draft", "case", "round",
                         "prompt_tokens", "output_tokens", "prefill_tps", "decode_tps", "engine_ms",
                         "decode_hits", "decode_misses", "decode_upload_mib", "correct", "exact"])
        settings = [(s, r) for s in args.slots for r in (args.reserve if s == "auto" else [None])]
        for slots, reserve in settings:
            with engine(args, slots, reserve) as (base, model, plan):
                for draft in (0, 7):
                    for case, (prompt, limit) in CASES.items():
                        speeds = []
                        for index in range(args.rounds + 1):
                            r = native_generate(base, model, prompt, limit, draft=draft)
                            s = r["native"]
                            good = validate(case, r, "native", "7" if draft else "off")
                            if draft and not (s["neural_draft"] and s["draft_calls"]):
                                raise RuntimeError("missing DFlash work")
                            output = s["tokens"], s["eos"]
                            exact = controls.setdefault(case, output) == output
                            mismatches += int(not (good and exact))
                            print(json.dumps(dict(requested=slots, plan=plan, draft=draft,
                                                  case=case, index=index, result=r),
                                             ensure_ascii=False), file=raw, flush=True)
                            writer.writerow([slots, reserve, plan["total_slots"], plan["pool_bytes"] / 2**20,
                                             plan["retries"], draft, case, index, s["processed"],
                                             len(s["tokens"]), round(s["prefill_per_second"], 2),
                                             round(s["decode_per_second"], 2),
                                             round(s["prefill_ms"] + s["decode_ms"], 2),
                                             s["decode_hits"], s["decode_misses"],
                                             round(s["decode_uploaded_bytes"] / 2**20, 2), good, exact])
                            file.flush()
                            if index:
                                speeds.append(s["decode_per_second"])
                        print(slots, draft, case, round(median(speeds), 2), "tok/s",
                              mismatches, "cumulative mismatches", flush=True)
            time.sleep(2)
    if mismatches:
        raise ValueError(f"{mismatches} incorrect or token-divergent requests. Inspect raw.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    exe = "portable-moe.exe" if os.name == "nt" else "portable-moe"
    parser.add_argument("--exe", type=Path, default=Path("target/release") / exe)
    parser.add_argument("--slots", nargs="+", default=["64", "112", "auto"])
    parser.add_argument("--reserve", type=int, nargs="+", default=[1024])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or min(args.reserve) < 512:
        parser.error("use positive rounds and reserve at least 512 MiB")
    sweep(args)
