"""First-request Qwen4 benchmark. Run each engine/case in a new process."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


LENGTHS = {"25k": 25_600, "50k": 51_200, "100k": 102_400, "200k": 204_800}
CASES = ("structured", "conversation", "prose", *LENGTHS)
LOOKUP_POSITIONS = (25, 50, 75)


def lookup_target(case, percent):
    # Qwen4 separates every digit. Fixed-width numeric pairs take 12 tokens per line.
    rows = (LENGTHS[case] - 100) // 12
    return rows, rows * percent // 100


def messages(case, lookup_percent=50):
    if case == "structured":
        prompt = ("Produce a JSON array of exactly 8 records for a small orchard. "
                  'Each record has keys "id", "fruit", "crates". Use IDs 1 to 8 in order. '
                  "Use integers for crate counts and short fruit names. Return only the array, optionally in a JSON code block.")
    elif case == "conversation":
        return [
            {"role": "user", "content": "Help me plan a library event. We have a room for 24 people."},
            {"role": "assistant", "content": "What activity and time do you have in mind?"},
            {"role": "user", "content": "We have 90 minutes for a book swap. Write a friendly invitation "
             "of about 100 words. Mention the room capacity and the time available."},
        ]
    elif case == "prose":
        prompt = ("Write a story of about 130 words about a violin maker who discovers a letter "
                  "hidden in an old instrument. Use the name Lisbon in the story. No title.")
    else:
        rows, key = lookup_target(case, lookup_percent)
        records = "".join(f"{i:05d} {(i * 7919 + 137) % 100000:05d}\n" for i in range(rows))
        prompt = ("The following table contains a five-digit key and its five-digit code per line.\n"
                  + records + f"Find the code for key {key:05d}. Start your answer with the "
                  "five-digit code, preserving leading zeros. Then explain in about 80 words "
                  "how to verify the lookup without changing the source table.")
    return [{"role": "user", "content": prompt}]


def check_answer(case, output, lookup_percent=50):
    """Basic task checks, never a general assessment of correctness."""
    if case == "structured":
        try:
            text = output.strip()
            if text.startswith("```json\n") and text.endswith("```"):
                text = text[8:-3]
            items = json.loads(text)
            return (isinstance(items, list) and len(items) == 8 and
                    all(isinstance(item, dict) and item.get("id") == i
                        and isinstance(item.get("fruit"), str)
                        and type(item.get("crates")) is int for i, item in enumerate(items, 1)))
        except ValueError:
            return False
    if case == "conversation":
        return "24" in output and "90" in output
    if case == "prose":
        return "lisbon" in output.lower() and len(output.split()) >= 60
    _, key = lookup_target(case, lookup_percent)
    expected = f"{(key * 7919 + 137) % 100000:05d}"
    return expected in output[:80]


def rates(n_prompt, n_output, first, last):
    if n_prompt < 1 or n_output < 2 or not 0 < first < last:
        raise ValueError("insufficient tokens or invalid token timestamps")
    return dict(ttft_s=round(first, 6), prefill_tps=round(n_prompt / first, 3),
                decode_tps=round((n_output - 1) / (last - first), 3),
                last_s=round(last, 6))


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def native_flags(kernel, engine, draft_vocab):
    flags = []
    if kernel in ("f16", "matrix", "matrix-all"):
        flags += ["--prefill-kernel", "matrix" if kernel == "matrix-all" else "f16"]
    if kernel in ("matrix", "matrix-all"):
        flags += ["--expert-kernel", "matrix", "--overlap-transfers"]
    if engine == "dflash":
        flags += ["--draft", "7", "--dflash", "--verify-window", "adaptive",
                  "--draft-vocab", draft_vocab]
    return flags


def run_native(args, ctx, engine, path, message_path):
    result = path.with_suffix(".json")
    command = [args.native, "native", "--dir", args.model_dir, "--messages-file", message_path,
               "--output", result, "--tokens", str(args.limit), "--context", str(ctx),
               "--slots", args.slots, "--cache-layout", "tiered", "--cache-policy", "adaptive",
               "--gpu-route-layers", "40", "--expert-host-mib", str(args.host_mib),
               "--short-windows", "--kv-cache", args.kv]
    command += native_flags(args.kernel, engine, args.draft_vocab)
    with path.with_suffix(".log").open("x", encoding="utf8") as log:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=log, check=True, timeout=args.timeout)
    data = json.loads(result.read_text(encoding="utf8"))
    report, ids = data["report"], data["prompt_ids"]
    if report["cached"] or report["cancelled"] or report["prompt_tokens"] != len(ids):
        raise ValueError("incomplete native request or cached prompt")
    if (engine == "dflash") != report["neural_draft"]:
        raise ValueError("unexpected draft mode")
    timing = rates(len(ids), len(report["tokens"]), data["first_token_ms"] / 1000,
                   data["last_token_ms"] / 1000)
    return ids, report["tokens"], report["output"], timing, data["cache_plan"]["total_slots"]


def read_events(stream, start, clock=time.perf_counter):
    tokens, text = [], []
    first = last = final = None
    for raw in stream:
        if not raw.startswith(b"data:"):
            continue
        payload = raw[5:].strip()
        if payload == b"[DONE]":
            break
        event = json.loads(payload)
        if event.get("stop"):
            final = event
            break
        # The Qwen4 server can stream a separate end token before its
        # final event. Match the native engine's visible-token convention.
        visible = [t for t in event.get("tokens", []) if t not in (248044, 248046)]
        if visible:
            last = clock() - start
            first = last if first is None else first
            tokens.extend(visible)
            text.append(event["content"])
    if not final or not tokens:
        raise ValueError("missing final event or streamed token IDs")
    return tokens, "".join(text), first, last, final


@contextmanager
def server_url(command, args, path, cwd=None):
    # Let the OS pick a fresh loopback port by default. A previous HTTP
    # process may still have a connection in TIME_WAIT on Linux.
    address = ("127.0.0.1", args.port)
    with socket.socket() as probe:
        probe.bind(address)
        port = probe.getsockname()[1]
    command[command.index("--port") + 1] = str(port)
    url = f"http://127.0.0.1:{port}"
    with path.with_suffix(".log").open("x", encoding="utf8") as log:
        server = subprocess.Popen(command, stdout=log, stderr=log, cwd=cwd)
        try:
            deadline = time.monotonic() + args.timeout
            while server.poll() is None:
                if time.monotonic() > deadline:
                    raise TimeoutError("server did not become ready")
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            break
                        time.sleep(0.2)
                except (URLError, TimeoutError):
                    time.sleep(0.2)
            if server.poll() is not None:
                raise RuntimeError(f"server exited, see {path}.log")
            yield url
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def basalt_response(stream, start, clock=time.perf_counter):
    parts = []
    first = last = usage = None
    for raw in stream:
        if not raw.startswith(b"data:"):
            continue
        payload = raw[5:].strip()
        if payload == b"[DONE]":
            break
        event = json.loads(payload)
        if event.get("error"):
            raise ValueError(event["error"])
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            if delta.get("reasoning_content"):
                raise ValueError("thinking enabled on Basalt")
            if delta.get("content"):
                last = clock() - start
                first = last if first is None else first
                parts.append(delta["content"])
    if not usage or not parts or usage.get("prompt_tokens_details", {}).get("cached_tokens", 0):
        raise ValueError("missing usage, empty response or cached prompt on Basalt")
    if usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0):
        raise ValueError("unexpected reasoning tokens")
    return "".join(parts), first, last, usage


def run_basalt(args, ctx, case, path, request_messages):
    root = args.basalt_dir.resolve()
    binary = (args.basalt_engine or root / "bin" / "basalt").resolve()
    command = [args.basalt_python.absolute(), "-m", "serve.server", "--model", args.basalt_pack.resolve(),
               "--engine-bin", binary, "--host", "127.0.0.1", "--port", str(args.port),
               "--alias", "qwen4", "--gpu", "0", "--max-running", "1", "--health-loading", "503",
               "--max-context", str(ctx), "--kv", "int8" if args.kv == "int8" else "fp16",
               "--drafter", "dflash2"]
    with server_url(command, args, path, cwd=root) as url:
        body = dict(model="qwen4", messages=request_messages, temperature=0, max_tokens=args.limit,
                    stream=True, enable_thinking=False, reasoning_effort="none",
                    stream_options={"include_usage": True})
        request = Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        with urlopen(request, timeout=args.timeout) as stream:
            output, first, last, usage = basalt_response(stream, start)
        path.with_suffix(".json").write_text(json.dumps(dict(
            output=output, first=first, last=last, usage=usage)), encoding="utf8")
        n, m = usage["prompt_tokens"], usage["completion_tokens"]
        return dict(prompt=n, output=m, **rates(n, m, first, last), slots=None,
                    check=check_answer(case, output, args.lookup_percent), prompt_sha256=None, output_sha256=None,
                    text_sha256=digest(output))


def run_llama(args, ctx, ids, path, *, vulkan=False):
    kv = {"int8": "q8_0", "f16": "f16"}[args.kv]
    shard = Path(args.model_dir) / "Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf"
    server = args.llama_vulkan_server if vulkan else args.llama_server
    command = [server, "--model", shard, "--parallel", "1", "--host", "127.0.0.1",
               "--port", str(args.port), "--ctx-size", str(ctx), "--no-warmup",
               "--cache-type-k", kv, "--cache-type-v", kv, "--flash-attn", "on",
               "--fit", "on", "--fit-target", "1024", "--reasoning", "off"]
    device = args.vulkan_device if vulkan else args.device
    if device:
        command += ["--device", device]
    with server_url(command, args, path) as url:
        body = dict(prompt=ids, temperature=0, n_predict=args.limit, stream=True,
                    cache_prompt=False, return_tokens=True, seed=42)
        request = Request(url + "/completion", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        with urlopen(request, timeout=args.timeout) as stream:
            tokens, text, first, last, final = read_events(stream, start)
        path.with_suffix(".json").write_text(json.dumps(dict(
            tokens=tokens, output=text, first=first, last=last, final=final)), encoding="utf8")
        if final["timings"]["prompt_n"] != len(ids) or final["timings"].get("cache_n", 0):
            raise ValueError("llama.cpp prompt length changed")
        return ids, tokens, text, rates(len(ids), len(tokens), first, last), None


def benchmark(args):
    if "llama-vk" in args.engines and not args.llama_vulkan_server:
        raise ValueError("llama-vk requires --llama-vulkan-server")
    for index, engine in enumerate(args.engines):
        if engine in ("llama", "llama-vk") and not {"native", "dflash"}.intersection(args.engines[:index]):
            raise ValueError("run a native engine first to obtain exact prompt IDs")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf8")
    with (args.out / "metrics.csv").open("x", encoding="utf8", newline="") as output:
        writer = None
        for case in args.cases:
            message_path = args.out / f"{case}.messages.json"
            request_messages = messages(case, args.lookup_percent)
            message_path.write_text(json.dumps(request_messages), encoding="utf8")
            ctx = max(2048, LENGTHS.get(case, 0) + args.limit + 512)
            prompt_ids = None
            for engine in args.engines:
                path = args.out / f"{case}-{engine}"
                print(f"Starting {path}", flush=True)
                row = dict(case=case, engine=engine, context=ctx, kv=args.kv,
                           messages_sha256=digest(request_messages))
                if engine == "basalt":
                    row.update(run_basalt(args, ctx, case, path, request_messages))
                else:
                    if engine in ("llama", "llama-vk"):
                        trial = run_llama(args, ctx, prompt_ids, path, vulkan=engine == "llama-vk")
                    else:
                        trial = run_native(args, ctx, engine, path, message_path)
                    ids, tokens, text, timing, slots = trial
                    if prompt_ids is not None and ids != prompt_ids:
                        raise ValueError("engine inputs differ")
                    prompt_ids = ids
                    row.update(prompt=len(ids), output=len(tokens), **timing, slots=slots,
                               check=check_answer(case, text, args.lookup_percent), prompt_sha256=digest(ids),
                               output_sha256=digest(tokens), text_sha256=digest(text))
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                output.flush()
                print(case, engine, row["prompt"], row["output"], row["ttft_s"],
                      row["decode_tps"], "check", row["check"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new local directory for logs and metrics")
    parser.add_argument("--native", default="target/release/portable-moe")
    parser.add_argument("--llama-server", default="llama-server")
    parser.add_argument("--llama-vulkan-server", help="optional second llama.cpp build for llama-vk")
    parser.add_argument("--vulkan-device", default="Vulkan0", help="device for llama-vk only")
    parser.add_argument("--basalt-dir", type=Path, default=Path("basalt"))
    parser.add_argument("--basalt-engine", type=Path, help="override the Basalt engine executable")
    parser.add_argument("--basalt-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--basalt-pack", type=Path, default=Path("Qwen4-35B-A3B-NVFP4.basalt"))
    parser.add_argument("--model-dir", default="artifacts/qwen4-q2k")
    parser.add_argument("--engines", nargs="+", choices=("native", "dflash", "llama", "llama-vk", "basalt"),
                        default=["native", "dflash", "llama"])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--lookup-percent", type=int, choices=LOOKUP_POSITIONS, default=50,
                        help="position of the requested key in long tables (default 50)")
    parser.add_argument("--device", help="llama.cpp device, e.g. CUDA0 or Vulkan0")
    parser.add_argument("--port", type=int, default=0, help="loopback port, default automatic")
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--slots", default="adaptive")
    parser.add_argument("--host-mib", type=int, default=11080)
    parser.add_argument("--kernel", choices=("matrix-all", "matrix", "f16", "standard"), default="f16",
                        help="matrix uses FP16 dense and matrix experts, matrix-all uses matrix for both")
    parser.add_argument("--draft-vocab", choices=("full", "guarded", "reduced"), default="full",
                        help="DFlash proposal vocabulary, with full target verification")
    parser.add_argument("--kv", choices=("f16", "int8"), default="int8")
    parser.add_argument("--timeout", type=int, default=3600)
    benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
