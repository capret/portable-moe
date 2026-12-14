"""Independent NumPy oracle for the native DeepSeek block checks.

Requires numpy and ml_dtypes for validation only. Implements the text path
from the pinned DeepSeek-V4.1-Flash-1017 inference/model.py and kernel.py.
"""
import argparse
import json
from pathlib import Path
import struct

import ml_dtypes as ml
import numpy as np

from fetch_deepseek_block import TOKENS, REVISION, REPO, engram_rows

# Accumulate long dot products in double precision to avoid dependency
# on the host BLAS reduction order. Keep layer boundaries in model dtypes.
ACCUM = np.float64


def read(path):
    blob = path.read_bytes()
    size, = struct.unpack_from("<Q", blob)
    header = json.loads(blob[8:8 + size])
    types = {"F32": "<f4", "BF16": ml.bfloat16, "I8": np.uint8,
             "F8_E4M3": ml.float8_e4m3fn, "F8_E8M0": ml.float8_e8m0fnu}
    arrays = {}
    for name, t in header.items():
        if name != "__metadata__":
            lo, hi = t["data_offsets"]
            raw = memoryview(blob)[8 + size + lo:8 + size + hi]
            arrays[name.removeprefix("layers.0.").removeprefix("layers.1.")] = np.frombuffer(
                raw, types[t["dtype"]]).reshape(t["shape"])
    return arrays


def bf(x):
    return x.astype(ml.bfloat16).astype(np.float32)


def quant(x):
    blocks = x.reshape(-1, 32)
    amax = np.maximum(np.max(np.abs(blocks), axis=-1, keepdims=True), 1e-4)
    scale = np.exp2(np.ceil(np.log2(amax / 448)))
    q = (blocks / scale).astype(ml.float8_e4m3fn)
    return (q.astype(np.float32) * scale).reshape(x.shape)


def linear(t, name, x, groups=1):
    w = t[name + ".weight"]
    scales = t[name + ".scale"].astype(np.float32)
    rows = w.shape[0]
    if w.dtype == np.uint8:
        # Assemble the two E2M1 nibbles in storage order.
        codes = np.stack([w & 15, w >> 4], axis=-1).reshape(rows, -1)
        table = np.arange(16, dtype=np.uint8).view(ml.float4_e2m1fn).astype(np.float32)
        dense = table[codes].reshape(rows, -1, 32) * scales[:, :, None]
    else:
        dense = w.astype(np.float32).reshape(rows // 32, 32, -1, 32)
        dense *= scales[:, None, :, None]
    matrix = dense.reshape(groups, rows // groups, -1)
    y = np.einsum("tgi,goi->tgo", quant(x).reshape(len(x), groups, -1), matrix, dtype=ACCUM).astype(np.float32)
    return bf(y.reshape(len(x), rows))


def rms(x, weight):
    return bf(x * weight.astype(np.float32) / np.sqrt((x*x).mean(-1, keepdims=True) + 1e-20))


def rotate(v, sign):
    freqs = 10000 ** (-np.arange(32, dtype=np.float32) / 32)
    angles = np.arange(len(v), dtype=np.float32)[:, None, None] * freqs * sign
    z = v[..., -64:].copy().view(np.complex64) * np.exp(1j * angles)
    v[..., -64:] = bf(z.view(np.float32))
    return v


def attention(t, x):
    q = rms(linear(t, "attn.wq_a", x), t["attn.q_norm.weight"])
    q = rotate(linear(t, "attn.wq_b", q).reshape(len(x), 64, 512), 1)
    kv = rms(linear(t, "attn.wkv", x), t["attn.kv_norm.weight"])
    kv = quant(rotate(kv[:, None, :], 1).reshape(len(x), 512))
    scores = q @ kv.T / np.sqrt(np.float32(512))
    scores = np.where(np.tri(len(x))[:, None, :], scores, -np.inf)
    peak = scores.max(-1, keepdims=True)
    weights = np.exp(scores - peak)
    denom = weights.sum(-1, keepdims=True) + np.exp(t["attn.attn_sink"][:, None] - peak)
    out = rotate(bf((bf(weights) @ kv) / denom), -1).reshape(len(x), -1)
    return linear(t, "attn.wo_b", linear(t, "attn.wo_a", out, groups=8))


def expert(t, key, x, weight):
    gate = np.minimum(10, linear(t, key + ".w1", x))
    up = linear(t, key + ".w3", x).clip(-10, 10)
    activated = gate / (1 + np.exp(-gate)) * up * weight
    return linear(t, key + ".w2", bf(activated))


def mixes(t, key, streams):
    flat = streams.reshape(len(streams), -1).astype(ACCUM)
    logits = flat @ t[key + "_fn"].T / np.sqrt((flat**2).mean(-1, keepdims=True) + 1e-20)
    logits = logits.astype(np.float32)
    scale = np.repeat(t[key + "_scale"], [4, 4, 16])
    a = logits * scale + t[key + "_base"]
    pre = 1 / (1 + np.exp(-a[:, :4])) + 1e-6
    post = 2 / (1 + np.exp(-a[:, 4:8]))
    comb = a[:, 8:].reshape(-1, 4, 4)
    comb = np.exp(comb - comb.max(-1, keepdims=True))
    comb = comb / comb.sum(-1, keepdims=True) + 1e-6
    for i in range(20):
        if i:
            comb /= comb.sum(-1, keepdims=True) + 1e-6
        comb /= comb.sum(-2, keepdims=True) + 1e-6
    return pre, post, comb


def engram(directory, x):
    t = read(directory / "engram-1.safetensors")
    ids = engram_rows(np.fromfile(directory / "engram-map.bin", dtype="<u4"))
    embedding = []
    for index in ids.flat:
        key = f"engram.embed.{index}."
        raw = t[key + "weight"].astype(np.float32).reshape(8, 32)
        embedding.append(raw * t[key + "scale"].astype(np.float32)[:, None])
    kv = linear(t, "engram.wkv", bf(np.stack(embedding).reshape(len(x), -1)))
    keys = kv[:, :-5120].reshape(x.shape)
    weight = t["engram.q_weight"].astype(np.float32) * t["engram.k_weight"].astype(np.float32)
    dot = (x * weight * keys).sum(-1)
    for v in (x, keys):
        dot /= np.sqrt((v*v).mean(-1) + 1e-20)
    dot /= np.sqrt(np.float32(5120))
    gate = np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)
    return bf(x + kv[:, None, -5120:] / (1 + np.exp(-gate[:, :, None])))


def reference(directory, only_routes, layer, previous):
    t = read(directory / f"block-{layer}.safetensors")
    if layer == 0:
        emb = np.stack([t[f"embed.{i}.weight"] for i in TOKENS]).astype(np.float32)
        streams = np.repeat(emb[:, None, :], 4, axis=1)
    else:
        streams = engram(directory, previous["streams"])
        emb = bf((streams * previous["next_pre"][:, :, None]).sum(1))
    pre, post, comb = mixes(t, "hc_attn", streams)
    attn = attention(t, rms(emb, t["attn_norm.weight"]))
    streams = bf(comb.transpose(0, 2, 1) @ streams + post[:, :, None]*attn[:, None, :])
    next_pre, post, comb = mixes(t, "hc_ffn", streams)
    x = rms(bf((streams * pre[:, :, None]).sum(1)), t["ffn_norm.weight"])
    logits = x.astype(ACCUM) @ t["ffn.gate.weight"].astype(ACCUM).T
    scores = np.sqrt(np.logaddexp(0, logits.astype(np.float32)))
    ids = np.argsort(-(scores + t["ffn.gate.bias"]), axis=1, kind="stable")[:, :6]
    weights = np.take_along_axis(scores, ids, axis=1)
    weights *= 1.5 / (weights.sum(1, keepdims=True) + 1e-20)
    print("Top six per token", ids.tolist())
    print("Required experts", np.unique(ids).tolist())
    if only_routes:
        return None
    y = np.zeros_like(x)
    for i in np.unique(ids):
        rows, cols = np.where(ids == i)
        tensors = read(directory / f"expert-{layer}-{i}.safetensors")
        y[rows] += expert(tensors, f"ffn.experts.{i}", x[rows], weights[rows, cols, None])
    y += expert(t, "ffn.shared_experts", x, 1)
    out = bf(comb.transpose(0, 2, 1) @ streams + post[:, :, None]*bf(y)[:, None, :])
    return {"tokens": TOKENS, "experts": ids, "weights": weights,
            "attention": attn, "next_pre": next_pre, "streams": out}


def main():
    global ACCUM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("artifacts/deepseek41"))
    parser.add_argument("--routes-only", action="store_true")
    parser.add_argument("--output", type=Path, help="JSON from deepseek-block --output")
    parser.add_argument("--layers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--fp32", action="store_true", help="use host FP32 dot products")
    parser.add_argument("--isolate", action="store_true",
                        help="start each block from the preceding Rust output")
    args = parser.parse_args()
    ACCUM = np.float32 if args.fp32 else np.float64
    if args.isolate and not args.output:
        parser.error("--isolate needs --output")
    if not args.routes_only and not args.output:
        parser.error("provide --output from the Rust run or use --routes-only")
    actual = json.loads(args.output.read_text()) if args.output else None
    if actual is not None and len(actual) != args.layers:
        parser.error("layer count differs from Rust output")
    ref = None
    for layer in range(args.layers):
        print("Layer", layer)
        if args.isolate and layer:
            prev = actual[layer - 1]
            ref = {"streams": np.array(prev["streams"], dtype=np.float32).reshape(len(TOKENS), 4, -1),
                   "next_pre": np.array(prev["next_pre"], dtype=np.float32)}
        ref = reference(args.dir, args.routes_only and layer == args.layers - 1, layer, ref)
        if actual is not None and ref is not None:
            result = actual[layer]
            if (result["layer"], result["model"], result["revision"]) != (layer, REPO, REVISION):
                raise ValueError("checkpoint or layer mismatch")
            compare(result, ref)


def compare(actual, ref):
    for name in ["tokens", "experts"]:
        np.testing.assert_array_equal(actual[name], ref[name])
    failed = []
    for name in ["weights", "attention", "next_pre", "streams"]:
        expected = ref[name].reshape(len(TOKENS), -1)
        got = np.asarray(actual[name]).reshape(expected.shape)
        err = np.linalg.norm(expected - got, axis=1) / np.linalg.norm(expected, axis=1)
        print(name, "max relative L2", float(err.max()))
        if not np.all(np.isfinite(err)) or err.max() > 0.005:
            failed.append(name)
    if failed:
        raise ValueError(f"relative L2 exceeds 0.5% for {failed}")


if __name__ == "__main__":
    main()
