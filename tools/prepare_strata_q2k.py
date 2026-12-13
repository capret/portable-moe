"""Convert the local three-shard Qwen4 Q2_K layout using Strata Control's own splitter.

Run with artifacts/strata/python/python.exe. Only metadata and tensor row
boundaries change. Strata reads the original PLE table from shard 2.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
PLE = "per_layer_token_embd.weight"


def parts(tensor, splits):
    if tensor.name not in splits:
        yield tensor.name, tensor.data
        return
    rows = int(tensor.shape[1])
    data = tensor.data.reshape(-1).view("uint8").reshape(rows, -1)
    cursor = 0
    for name, start, end in splits[tensor.name]:
        if cursor != start or not start < end <= rows:
            raise ValueError(f"invalid row range for {name}")
        yield name, data[start:end]
        cursor = end
    if cursor != rows:
        raise ValueError(f"unmapped rows in {tensor.name}")


def prepare(source, target, control, verify_only):
    sys.path.insert(0, str(control / "tools"))
    import qwen4_split_gguf as splitter
    import numpy as np
    reader = splitter.gguf.GGUFReader
    files = [source / f"Qwen4-35B-A3B-Q2_K-{i:05}-of-00003.gguf" for i in range(1, 4)]
    shards = [reader(str(f)) for f in files]
    first = shards[0]
    meta = {k: f.contents() for k, f in first.fields.items() if k.startswith("qwen4exp.")}
    if meta["qwen4exp.block_count"] != 40 or meta.get("qwen4exp.nextn_predict_layers", 0):
        raise ValueError("expected the 40-layer Q2_K model without an MTP block")
    tensors = [t for shard in shards for t in shard.tensors]
    if len(set(t.name for t in tensors)) != len(tensors) or not any(t.name == PLE for t in shards[1].tensors):
        raise ValueError("duplicate tensors or missing PLE table in shard 2")
    print("Source tensor counts", [len(shard.tensors) for shard in shards], flush=True)
    splits = splitter.merged_splits(meta)
    if not verify_only:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        if shutil.disk_usage(target.parent).free < sum(t.data.nbytes for t in tensors if t.name != PLE) + 2**31:
            raise OSError("insufficient space for the Strata trunk and pack")
        # Control 0.1.78 opens just one input file. Give its reader the
        # metadata from shard 1 and the read-only tensor views from all shards.
        first.tensors = tensors
        argv = ["qwen4_split_gguf.py", "--gguf", str(files[0]), "--out", str(target)]
        with patch.object(splitter.gguf, "GGUFReader", return_value=first), patch.object(sys, "argv", argv):
            if splitter.main():
                raise RuntimeError("Strata splitter failed")

    view = reader(str(target))
    pending = {t.name: t for t in view.tensors}
    verified = 0
    for t in tensors:
        if t.name == PLE:
            continue
        for name, data in parts(t, splits):
            out = pending.pop(name)
            if out.tensor_type != t.tensor_type or out.data.shape != data.shape:
                raise ValueError(f"unexpected tensor format for {name}")
            a = data.reshape(-1).view("uint8")
            b = out.data.reshape(-1).view("uint8")
            chunk = 4 * 1024 * 1024
            for offset in range(0, len(a), chunk):
                if not np.array_equal(a[offset:offset + chunk], b[offset:offset + chunk]):
                    raise ValueError(f"weight mismatch in {name} at byte {offset}")
            verified += len(a)
    if pending or len(view.tensors) != 1021:
        raise ValueError(f"unexpected output tensor inventory ({len(view.tensors)})")
    print(f"Verified {len(view.tensors)} tensors, {verified} bytes, PLE retained in {files[1].name}")


def configure(source, target, control, output):
    """Write two offline HIP server configurations using an existing verified pack."""
    sys.path.insert(0, str(control))
    from strata_control import qwen4_family as qwen4

    folder = target.parent
    profile = folder / "profile.bin"
    ple = source / "Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf"
    engine = control / "hip" / "strata.exe"
    pack = folder / "pack"
    for path in [target, ple, engine, pack / "native_experts.txt", pack / "tokenizer" / "vocab.json"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=True)
    if not profile.exists():
        qwen4.write_uniform_profile(profile, backend="hip")
    for name, cache, log in [("server", "auto", "engine"), ("limited", "2560", "limited")]:
        args = qwen4.gguf_engine_args(target, ple, pack=pack, profile=profile,
                                      backend="hip", ctx=2048, kv="fp16")
        for key, value in [("--prefill", "1024"), ("--vram-reserve-mib", "1024"),
                           ("--expert-cache", cache)]:
            args[args.index(key) + 1] = value
        # The native pack needs a two-row verify window even without an MTP
        # head. Disable both lookup modes and check draft_n in the client.
        args.extend(["--prompt-cache", "0", "--suffix-draft", "0", "--lookup-max-t", "0"])
        config = dict(exe=str(engine), args=args, cwd=str(control), tokenizer=str(pack / "tokenizer"),
                      model_name="Qwen4-35B-A3B-Q2_K", arch=qwen4.ARCH, log=str(output / f"{log}.log"),
                      lib_dirs=[str(engine.parent)], port=8760, drafting="off", mtp=False,
                      backend="hip", **qwen4.effort_keys("off"))
        with (output / f"{name}.json").open("x", encoding="utf-8") as f:
            json.dump(config, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ARTIFACTS / "qwen4-q2k")
    parser.add_argument("--control", type=Path, default=ARTIFACTS / "strata")
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "strata" / "q2k" / "trunk40.gguf")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify-only", action="store_true")
    action.add_argument("--config-dir", type=Path, help="only write server configs for a prepared pack")
    opts = parser.parse_args()
    if opts.config_dir:
        configure(opts.source.resolve(), opts.out.resolve(), opts.control.resolve(), opts.config_dir.resolve())
    else:
        prepare(opts.source, opts.out, opts.control, opts.verify_only)
