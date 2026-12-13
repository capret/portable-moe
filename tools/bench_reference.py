"""Run identical Qwen4 workloads against one local server at a time."""
import argparse
from functools import partial
import json
import math
from pathlib import Path
import re
from urllib.request import urlopen

from smoke_qwen import generate, log_prompt, native_generate


CASES = {
    "primes": ("List the first eight prime numbers in ascending order, separated by commas.", 40),
    "log": (log_prompt(), 256),
}
PORTS = {"llama.cpp": 8743, "strata": 8080, "native": 8758}


def read_json(url):
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def model_id(models, requested):
    ids = [m["id"] for m in models]
    if requested:
        if requested not in ids:
            raise ValueError(f"unknown --model {requested!r}, server advertises {ids}")
        return requested
    matches = [m for m in ids if "qwen435ba3b" in re.sub("[^a-z0-9]", "", m.lower())]
    if len(matches) != 1:
        raise ValueError(f"select the exact Qwen4-35B-A3B ID with --model from {ids}")
    return matches[0]


def validate(case, result, engine, draft=None):
    """Apply the same workload and answer checks to new runs and saved trials."""
    if (result["prompt"], result["max_tokens"]) != CASES[case]:
        raise ValueError(f"unexpected prompt or output cap for {case}")
    t = result["timings"]
    usage = result.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    cached = [n for n in (t.get("cache_n"), details.get("cached_tokens")) if n is not None]
    if not cached or any(n != 0 for n in cached):
        raise ValueError(f"{case} requires zero cached tokens, reported {cached}. "
                         "On Strata set --prompt-cache 0 and check slot reuse.")
    if draft == "off" and (t.get("draft_n") or result.get("native", {}).get("proposed")):
        raise ValueError("server offered speculative tokens during a drafting-off run")
    for key in ("prompt_n", "predicted_n", "prompt_ms", "predicted_ms",
                "prompt_per_second", "predicted_per_second"):
        value = t.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{case} has invalid engine timing {key}={value!r}")
    # Strata may use a different template. Record its actual processed count.
    if (engine != "strata" and t["prompt_n"] != (37 if case == "primes" else 614)
            or usage.get("prompt_tokens", t["prompt_n"]) != t["prompt_n"]):
        raise ValueError(f"unexpected processed prompt length for {case}")
    if result["finish_reason"] not in ("stop", "length"):
        raise ValueError(f"unfinished {case} request")
    answer = result["answer"]
    if case == "primes":
        return re.findall(r"\d+", answer) == "2 3 5 7 11 13 17 19".split()
    return bool(re.search(r"\b119[\s*]*(?:g\b|grams?\b)", answer, re.I))


def connect(args):
    base = f"http://127.0.0.1:{args.port or PORTS[args.engine]}"
    if args.engine == "native":
        state = read_json(base + "/api/state")
        native = state.get("native")
        if not native or not state["engine"]["running"] or state.get("active"):
            raise ValueError("native console must be loaded and idle")
        if args.draft != "off" and not native["dflash"]:
            raise ValueError("load the native console with DFlash 2 for this draft mode")
        meta = state["upstream"]["meta"]
        config = {k: native[k] for k in ("gpu_route_layers", "cache_layout", "cache_policy",
                                         "prefill_kernel", "expert_kernel", "prefill_routing",
                                         "slots", "dflash")}
        for key in ("overlap_transfers", "kv_cache", "short_windows", "max_running",
                    "requested_slots", "expert_host_mib"):
            if key in native:
                config[key] = native[key]
        if native.get("cache_plan"):
            config["cache_plan"] = native["cache_plan"]
        if args.draft != "off":
            config.update(draft_vocab=native["draft_vocab"], verify_window=native["verify_window"])
        config.update(pack=meta["ftype"], context=meta["n_ctx"], backend="wgpu/Vulkan")
        draft = {"off": 0, "7": 7, "auto": "auto"}[args.draft]
        return base, state["upstream"]["model"], config, partial(native_generate, draft=draft)

    model = model_id(read_json(base + "/v1/models")["data"], args.model)
    # Neither /props nor llama.cpp log parsing is required for Strata.
    config = {"pack": args.pack, "context": args.context, "backend": args.backend}
    return base, model, config, partial(generate, strata=args.engine == "strata")


def compare(args):
    base, model, config, request = connect(args)
    config.update(engine=args.engine, build=args.build, draft=args.draft, rounds=args.rounds,
                  temperature=0, cache_prompt=False, reasoning_effort="off")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with args.output.open("x", encoding="utf-8") as file:
        for case, (prompt, limit) in CASES.items():
            # A separate warm-up per workload. Keep it out of the measured file.
            validate(case, request(base, model, prompt, limit), args.engine, args.draft)
            for index in range(args.rounds):
                result = request(base, model, prompt, limit)
                passed = validate(case, result, args.engine, args.draft)
                failures += int(not passed)
                row = {"case": case, "round": index, "model": model, "config": config,
                       "passed": passed, "result": result}
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=file, flush=True)
                t = result["timings"]
                print(args.engine, case, index, t["prompt_per_second"], t["predicted_per_second"],
                      "OK" if passed else "ANSWER FAILED", flush=True)
    if failures:
        raise ValueError(f"{failures} answer checks failed. Raw trials retained for inspection.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=PORTS, default="llama.cpp")
    parser.add_argument("--port", type=int, help="localhost only. Defaults to 8743, 8080 or 8758")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", help="exact external /v1/models ID for an alias or multiple models")
    parser.add_argument("--pack", help="external weight format or Strata pack")
    parser.add_argument("--build", help="engine version or local build label")
    parser.add_argument("--backend", help="external backend, e.g. HIP or Vulkan")
    parser.add_argument("--context", type=int, help="configured external context length")
    parser.add_argument("--draft", choices=("off", "7", "auto", "mtp"),
                        help="sets native drafting, labels the external server's launch setting")
    args = parser.parse_args(argv)
    if args.rounds < 1 or (args.port is not None and not 1 <= args.port <= 65535):
        parser.error("use positive rounds and a valid port")
    if args.engine == "strata":
        if not all((args.pack, args.build, args.backend, args.context, args.draft)):
            parser.error("Strata requires --pack, --build, --backend, --context and --draft")
        if args.draft == "7":
            parser.error("7 is the native DFlash 2 setting")
    elif args.engine == "native":
        if args.draft == "mtp" or any((args.pack, args.context, args.model, args.backend)):
            parser.error("native uses its own model settings and --draft off, auto or 7")
    elif args.draft not in (None, "off"):
        parser.error("the llama.cpp reference uses --draft off")
    if args.context is not None and args.context <= 0:
        parser.error("--context must be positive")
    args.draft = args.draft or "off"
    return args


if __name__ == "__main__":
    compare(parse_args())
