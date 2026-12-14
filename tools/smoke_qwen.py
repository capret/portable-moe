"""Run an arithmetic smoke test and a longer timed request on a local Qwen MoE engine."""

import argparse
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen


def generate(base, model, prompt, limit, *, strata=False):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "seed": 42, "max_tokens": limit, "cache_prompt": False,
               "chat_template_kwargs": {"reasoning_effort": "off"}}
    if re.search(r"qwen3\.[56]-35b-a3b", model, re.I):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if strata:
        payload.update(stream=False, reasoning_effort="off",
                       chat_template_kwargs={"enable_thinking": False, "reasoning_effort": "off"})
    request = Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        reply = json.load(response)
    message = reply["choices"][0]["message"]
    answer = (message.get("content") or "").strip()
    timing = reply.get("timings")
    if not timing:
        raise ValueError("missing server timings, check the engine version and API endpoint")
    if strata and (message.get("reasoning_content") or message.get("reasoning")):
        raise ValueError("Strata returned reasoning despite the thinking-off request")
    if strata and timing.get("cache_n"):
        raise ValueError("Strata reused prompt tokens. Set --prompt-cache 0 and check slot reuse.")
    if not answer or (timing.get("predicted_n") or 0) < 1 or (timing.get("prompt_n") or 0) < 1:
        raise ValueError("server returned no answer or no measured tokens")
    return {"prompt": prompt, "max_tokens": limit, "answer": answer,
            "usage": reply.get("usage"), "timings": timing,
            "finish_reason": reply["choices"][0]["finish_reason"]}


def native_generate(base, model, prompt, limit, *, draft=0):
    payload = {"mode": "model", "prompt": prompt, "max_tokens": limit, "draft": draft,
               "cache_prompt": False}
    request = Request(base + "/api/runs", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        task = json.load(response)["id"]
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        time.sleep(0.25)
        with urlopen(base + "/api/state", timeout=10) as response:
            state = json.load(response)
        run = next((r for r in state["history"] if r["id"] == task), None)
        if run is None:
            continue
        if run["error"] or run["cancelled"]:
            raise RuntimeError(run["error"] or "stopped")
        stats = run["native"]
        if len(state["native"]["layers"]) != 40 or stats["hits"] + stats["misses"] == 0:
            raise RuntimeError("missing native routing telemetry")
        return {"prompt": prompt, "max_tokens": limit, "answer": run["output"].strip(),
                "elapsed_ms": run.get("elapsed_ms"),
                "timings": run["timings"], "native": stats,
                "cache_runtime": state["native"].get("cache_runtime"),
                "finish_reason": "stop" if stats["eos"] else "length"}
    raise TimeoutError("native request exceeded five minutes")


def run(port, native=False):
    base = f"http://127.0.0.1:{port}"
    if native:
        with urlopen(base + "/api/state", timeout=5) as response:
            state = json.load(response)
        if not state.get("native") or not state["upstream"]["model"]:
            raise ValueError("start console --native and load the checkpoint first")
        config = {"model": state["upstream"]["model"], "engine": "portable-moe/wgpu",
                  "slots_per_layer": state["native"]["slots"],
                  "context": state["upstream"]["meta"]["n_ctx"]}
        return compare(base, config, native_generate)
    with urlopen(base + "/v1/models", timeout=5) as response:
        models = json.load(response)["data"]
    model = next((m["id"] for m in models
                  if re.search(r"qwen(?:4|3\.[56])-35b-a3b", m["id"], re.I)), None)
    if model is None:
        raise ValueError("load a supported Qwen 35B-A3B checkpoint on the local model server first")
    with urlopen(base + "/props", timeout=5) as response:
        props = json.load(response)
    config = {"model": model, "engine": "llama.cpp", "seed": 42,
              "server_build": props.get("build_info"), "model_path": props.get("model_path"),
              "context": props.get("default_generation_settings", {}).get("n_ctx"),
              "slots": props.get("total_slots")}
    return compare(base, config, generate)


def log_prompt():
    rows = [f"Bin {idx:02d} received {7 * idx} grams of quartz on day {1 + idx % 7}."
            for idx in range(1, 33)]
    prompt = ("Read the following receiving log.\n" + "\n".join(rows) +
              "\nState the mass in bin 17, then explain in three sentences how to check the log for transcription errors.")
    return prompt


def compare(base, config, request):
    model = config["model"]
    arithmetic = request(base, model, "What is 17 + 25? Answer with just the number.", 16)
    arithmetic["passed"] = bool(re.fullmatch(r"42[.!]?", arithmetic["answer"]))
    prompt = log_prompt()
    longer = request(base, model, prompt, 256)
    longer["expected_mass_grams"] = 119
    longer["passed"] = bool(re.search(r"\b119\s*(?:g\b|grams?\b)", longer["answer"], re.I))
    return {**config, "temperature": 0,
            "cache_prompt": False, "reasoning_effort": "off",
            "arithmetic": arithmetic, "longer_request": longer}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.port or (8742 if args.native else 8743), args.native)
    report = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)
    if not result["arithmetic"]["passed"]:
        raise SystemExit("arithmetic check failed")
    if not result["longer_request"]["passed"]:
        raise SystemExit("bin 17 mass check failed")
