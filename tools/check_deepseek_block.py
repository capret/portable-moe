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

from fetch_deepseek_block import ENGRAM, HEAD_FILE, TOKENS, REVISION, REPO, engram_rows

# Accumulate long dot products in double precision to avoid dependency
# on the host BLAS reduction order. Keep layer boundaries in model dtypes.
ACCUM = np.float64
PAIRWISE_MIX = False
WIDE_QK = False
ORDERED = False
TOLERANCE = 0.005
LAYERS = 40
CANDIDATE_SOURCE = 20


def source_layer(layer):
    """Layer that projects compressed values and index keys."""
    if not 0 <= layer < LAYERS:
        raise ValueError(f"unsupported block {layer}")
    if layer < 2:
        return None
    if layer >= CANDIDATE_SOURCE:
        return CANDIDATE_SOURCE
    return 2 + 6 * ((layer - 2) // 6)


def index_source(layer):
    owner = source_layer(layer)
    if owner == CANDIDATE_SOURCE:
        return layer - (layer - CANDIDATE_SOURCE) % 4
    return owner


def read(path, *, mapped=False):
    blob = np.memmap(path, mode="r", dtype=np.uint8) if mapped else path.read_bytes()
    size, = struct.unpack_from("<Q", blob)
    header = json.loads(bytes(blob[8:8 + size]))
    types = {"F32": "<f4", "BF16": ml.bfloat16, "I8": np.uint8,
             "F8_E4M3": ml.float8_e4m3fn, "F8_E8M0": ml.float8_e8m0fnu}
    arrays = {}
    for name, t in header.items():
        if name != "__metadata__":
            lo, hi = t["data_offsets"]
            raw = memoryview(blob)[8 + size + lo:8 + size + hi]
            relative = name.split(".", 2)[-1] if name.startswith("layers.") else name
            arrays[relative] = np.frombuffer(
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
    if ORDERED:
        # RMSNorm.forward scales x by the reciprocal RMS before multiplying
        # by the learned weight. Keep the norm reduction in the dot dtype.
        variance = np.square(x, dtype=ACCUM).mean(-1, keepdims=True)
        inv = (1 / np.sqrt(variance + 1e-20)).astype(np.float32)
        return bf((x * inv) * weight.astype(np.float32))
    return bf(x * weight.astype(np.float32) / np.sqrt((x*x).mean(-1, keepdims=True) + 1e-20))


def rotate(v, sign, compressed=False, stride=1):
    dims = np.arange(32, dtype=np.float32)
    base = 160000 if compressed else 10000
    freqs = 1 / np.power(np.float32(base), dims / 32)
    if compressed:
        # YaRN transition for 32 and 1 rotations over the training length.
        bounds = 32 * np.log(65536 / (2 * np.pi * np.array([32, 1]))) / np.log(base)
        lo, hi = np.floor(bounds[0]), np.ceil(bounds[1])
        ramp = ((dims - lo) / (hi - lo)).clip(0, 1).astype(np.float32)
        freqs *= 1 - ramp * (15/16)
    angles = np.arange(len(v), dtype=np.float32)[:, None, None] * stride * freqs * sign
    z = v[..., -64:].copy().view(np.complex64) * np.exp(1j * angles)
    v[..., -64:] = bf(z.view(np.float32))
    return v


def fp4(x, size):
    blocks = x.reshape(-1, size)
    raw = np.max(np.abs(blocks), axis=1, keepdims=True) / 6
    if size == 16:
        scale = np.maximum(raw, 2**-9).astype(ml.float8_e4m3fn).astype(np.float32)
    else:
        scale = np.exp2(np.ceil(np.log2(np.maximum(raw, 2**-126))))
    codes = np.clip(blocks / scale, -6, 6).astype(ml.float4_e2m1fn)
    return bf(codes.astype(np.float32) * scale).reshape(x.shape)


def candidate_blocks(scores):
    """Rank only reachable blocks. The latest block always survives."""
    if len(scores) == 0:
        return []
    maxima = np.maximum.reduceat(scores, np.arange(0, len(scores), 8))
    maxima[-1] = np.inf
    ranked = np.argsort(-maxima, kind="stable")[:2048]
    return np.sort(ranked).tolist()


def filter_candidates(scores, groups):
    """Expand block IDs into a causal mask for one query."""
    valid = np.isin(np.arange(len(scores)) // 8, groups)
    if valid.sum() < min(512, len(scores)):
        raise ValueError("not enough visible candidates")
    return np.where(valid, scores, -np.inf)


def score_index(t, x, query, key, ratio, candidates=None):
    q = linear(t, "attn.indexer.wq_b", query).reshape(len(x), 32, 128)
    q = fp4(rotate(q, 1, True), 32)
    projection = t["attn.indexer.weights_proj.weight"].astype(ACCUM)
    weights = bf(bf((x.astype(ACCUM) @ projection.T).astype(np.float32)) / 64)
    contributions = bf(bf(np.maximum(q @ key.T, 0)) * weights[:, :, None])
    scores = bf(contributions.sum(1))
    visible = [row[:(i + 1) // ratio] for i, row in enumerate(scores)]
    selected = []
    for i, row in enumerate(visible):
        ranked = row if candidates is None else filter_candidates(row, candidates[i])
        ids = np.argsort(-ranked, kind="stable")[:512]
        selected.append(np.sort(ids).tolist())
    return {"indices": selected, "index_scores": visible}


def compressed_kv(t, x, query, ratio):
    def dense(name, src):
        w = t["attn." + name + ".weight"].astype(ACCUM)
        return (src.astype(ACCUM) @ w.T).astype(np.float32)

    n = len(x) // ratio
    if ratio == 1:
        if "attn.compressor.wgate.weight" in t:
            raise ValueError("unexpected ratio-one pooling gate")
        pooled = dense("compressor.wkv", x)
    else:
        pairs = x[:2*n].reshape(n, 2, x.shape[-1])
        score = dense("compressor.wgate", pairs)
        gate = np.exp(score - score.max(1, keepdims=True))
        pooled = (dense("compressor.wkv", pairs) * (gate / gate.sum(1, keepdims=True))).sum(1)
    latent = rms(bf(pooled), t["attn.compressor.norm.weight"])
    key = rms(bf(dense("indexer.wk", latent)), t["attn.indexer.k_norm.weight"])
    key = fp4(rotate(key[:, None, :], 1, True, ratio)[:, 0], 32)
    details = score_index(t, x, query, key, ratio)
    details["compressed"] = fp4(rotate(latent[:, None, :], 1, True, ratio)[:, 0], 16)
    if ratio == 1:
        details["index_keys"] = key
        details["candidate_blocks"] = [candidate_blocks(row) for row in details["index_scores"]]
    return details


def selected_mask(indices, n, ratio=2):
    """Source positions are relative to the compressed table, never to the local window."""
    mask = np.zeros((len(indices), n), dtype=bool)
    for pos, row in enumerate(indices):
        if (len(row) != min((pos + 1) // ratio, 512) or row != sorted(set(row))
                or any(i < 0 or i >= min((pos + 1) // ratio, n) for i in row)):
            raise ValueError(f"invalid compressed indices at token offset {pos}")
        mask[pos, row] = True
    return mask


def query_key_scores(q, kv):
    # Keep the FP32 scaling, softmax and value product identical. Only
    # vary the 512-term dot so a change at a BF16 midpoint is observable.
    if WIDE_QK:
        return (q.astype(np.float64) @ kv.astype(np.float64).T).astype(np.float32)
    return q @ kv.T


def ordered_attention(scores, mask, kv, sink):
    """Sum only visible keys, in causal order, with 64-column reduction tiles."""
    result = np.empty((*scores.shape[:2], kv.shape[1]), dtype=np.float32)
    for i, visible in enumerate(mask):
        logits = scores[i][:, visible]
        peak = logits.max(-1, keepdims=True)
        weights = activation_exp(logits - peak)
        denominator = np.zeros_like(peak)
        for start in range(0, weights.shape[1], 64):
            tile = weights[:, start:start + 64]
            while tile.shape[1] > 1:
                if tile.shape[1] % 2:
                    tile = np.pad(tile, ((0, 0), (0, 1)))
                tile = tile[:, ::2] + tile[:, 1::2]
            denominator += tile
        denominator += activation_exp(sink[:, None] - peak)
        values = np.zeros_like(result[i])
        for prob, row in zip(bf(weights).T, kv[visible]):
            values += prob[:, None] * row
        result[i] = bf(values / denominator)
    return result


def attention(t, x, layer, shared):
    source = source_layer(layer)
    compressed = source is not None
    ratio = 1 if source == CANDIDATE_SOURCE else 2
    if ("attn.compressor.wkv.weight" in t) != (layer == source):
        raise ValueError(f"unexpected compressor ownership at block {layer}")
    if ("attn.indexer.wq_b.weight" in t) != (layer == index_source(layer)):
        raise ValueError(f"unexpected indexer ownership at block {layer}")
    qr = rms(linear(t, "attn.wq_a", x), t["attn.q_norm.weight"])
    q = rotate(linear(t, "attn.wq_b", qr).reshape(len(x), 64, 512), 1, compressed)
    kv = rms(linear(t, "attn.wkv", x), t["attn.kv_norm.weight"])
    kv = quant(rotate(kv[:, None, :], 1, compressed).reshape(len(x), 512))
    mask = np.tri(len(x), dtype=bool) & ~np.tri(len(x), k=-128, dtype=bool)
    details = {}
    if layer == source:
        details = compressed_kv(t, x, qr, ratio)
        shared = {k: v for k, v in details.items() if k != "index_scores"}
    if compressed:
        if shared is None:
            raise ValueError(f"missing block {source} attention state")
        if layer != source and layer == index_source(layer):
            details = score_index(t, x, qr, shared["index_keys"], ratio, shared["candidate_blocks"])
            shared = {**shared, "indices": details["indices"]}
        extra, indices = shared["compressed"], shared["indices"]
        kv = np.concatenate((kv, extra))
        mask = np.concatenate((mask, selected_mask(indices, len(extra), ratio)), axis=1)
    # model.py passes head_dim**-0.5 to sparse_attn. kernel.py multiplies
    # the FP32 scores by this scale before rounding softmax weights to BF16.
    scores = query_key_scores(q, kv) * np.float32(q.shape[-1] ** -0.5)
    if ORDERED:
        output = ordered_attention(scores, mask, kv, t["attn.attn_sink"])
    else:
        scores = np.where(mask[:, None, :], scores, -np.inf)
        peak = scores.max(-1, keepdims=True)
        weights = np.exp(scores - peak)
        denom = weights.sum(-1, keepdims=True) + np.exp(t["attn.attn_sink"][:, None] - peak)
        output = bf((bf(weights) @ kv) / denom)
    out = rotate(output, -1, compressed).reshape(len(x), -1)
    return linear(t, "attn.wo_b", linear(t, "attn.wo_a", out, groups=8)), details, shared


def activation_exp(x):
    # Give scalar exponentials guard bits, retaining FP32 stage boundaries.
    if ORDERED:
        return np.exp(x.astype(np.float64)).astype(np.float32)
    return np.exp(x)


def expand(streams, post, comb, output):
    if ORDERED:
        # model.py hc_post multiplies and then sums along the stream axis.
        residual = (comb[..., None] * streams[:, :, None, :]).sum(axis=1)
    else:
        residual = comb.transpose(0, 2, 1) @ streams
    return bf(residual + post[:, :, None] * output[:, None, :])


def route(logits, bias):
    values = logits.astype(np.float32)
    if ORDERED:
        softplus = np.logaddexp(0, values.astype(np.float64)).astype(np.float32)
    else:
        softplus = np.logaddexp(0, values)
    scores = np.sqrt(softplus)
    ids = np.argsort(-(scores + bias), axis=1, kind="stable")[:, :6]
    weights = np.take_along_axis(scores, ids, axis=1)
    total = weights.sum(1, keepdims=True) + 1e-20
    if ORDERED:
        weights /= total
        weights *= 1.5
    else:
        weights *= 1.5 / total
    return ids, weights


def expert(t, key, x, weight):
    gate = np.minimum(10, linear(t, key + ".w1", x))
    up = linear(t, key + ".w3", x).clip(-10, 10)
    activated = gate / (1 + activation_exp(-gate)) * up * weight
    return linear(t, key + ".w2", bf(activated))


def mixes(t, key, streams):
    flat = streams.reshape(len(streams), -1).astype(ACCUM)
    weights = t[key + "_fn"]
    if PAIRWISE_MIX:
        # Each output sums 20,480 terms. A contiguous pairwise sum keeps
        # FP32 accumulation independent of the host BLAS tiling and FMA.
        dot = np.stack([(flat * row).sum(-1) for row in weights], axis=1)
    else:
        dot = flat @ weights.T
    logits = dot / np.sqrt((flat**2).mean(-1, keepdims=True) + 1e-20)
    logits = logits.astype(np.float32)
    scale = np.repeat(t[key + "_scale"], [4, 4, 16])
    a = logits * scale + t[key + "_base"]
    pre = 1 / (1 + activation_exp(-a[:, :4])) + 1e-6
    post = 2 / (1 + activation_exp(-a[:, 4:8]))
    comb = a[:, 8:].reshape(-1, 4, 4)
    comb = activation_exp(comb - comb.max(-1, keepdims=True))
    comb = comb / comb.sum(-1, keepdims=True) + 1e-6
    for i in range(20):
        if i:
            comb /= comb.sum(-1, keepdims=True) + 1e-6
        comb /= comb.sum(-2, keepdims=True) + 1e-6
    return pre, post, comb


def engram(directory, layer, x, tokens=TOKENS):
    t = read(directory / f"engram-{layer}.safetensors")
    for pos in range(len(TOKENS), len(tokens)):
        t.update(read(directory / f"extra-{layer}-{pos}.safetensors"))
    ids = engram_rows(np.fromfile(directory / "engram-map.bin", dtype="<u4"), layer, tokens)
    embedding = []
    for index in ids.flat:
        key = f"engram.embed.{index}."
        raw = t[key + "weight"].astype(np.float32).reshape(8, 32)
        embedding.append(raw * t[key + "scale"].astype(np.float32)[:, None])
    kv = linear(t, "engram.wkv", bf(np.stack(embedding).reshape(len(x), -1)))
    keys = kv[:, :-5120].reshape(x.shape)
    weight = t["engram.q_weight"].astype(np.float32) * t["engram.k_weight"].astype(np.float32)
    return engram_gate(x, keys, weight, kv[:, None, -5120:])


def engram_gate(x, keys, weight, value):
    if ORDERED:
        # The two RMS reductions stay in FP32. The signed dot uses
        # wide accumulation before multiplying the two reciprocals.
        dot = (x * weight * keys).sum(-1, dtype=np.float64).astype(np.float32)
        inv_x, inv_k = (1 / np.sqrt((v * v).mean(-1) + 1e-20) for v in (x, keys))
        dot *= inv_x * inv_k
        dot *= 1 / np.sqrt(np.float32(5120))
        logit = np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)
        gate = 1 / (1 + activation_exp(-logit))
        return bf(x + gate[:, :, None] * value)
    dot = (x * weight * keys).sum(-1)
    for v in (x, keys):
        dot /= np.sqrt((v*v).mean(-1) + 1e-20)
    dot /= np.sqrt(np.float32(5120))
    gate = np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)
    return bf(x + value / (1 + np.exp(-gate[:, :, None])))


def block_input(directory, t, layer, previous, tokens=TOKENS):
    if layer == 0:
        for pos in range(len(TOKENS), len(tokens)):
            t.update(read(directory / f"extra-0-{pos}.safetensors"))
        emb = np.stack([t[f"embed.{i}.weight"] for i in tokens]).astype(np.float32)
        streams = np.repeat(emb[:, None, :], 4, axis=1)
    else:
        streams = previous["streams"]
        if layer in ENGRAM:
            streams = engram(directory, layer, streams, tokens)
        emb = bf((streams * previous["next_pre"][:, :, None]).sum(1))
    return streams, emb


def expert_streams(directory, layer, t, ids, weights, x, streams, post, comb):
    y = np.zeros_like(x)
    for i in np.unique(ids):
        rows, cols = np.where(ids == i)
        tensors = read(directory / f"expert-{layer}-{i}.safetensors")
        y[rows] += expert(tensors, f"ffn.experts.{i}", x[rows], weights[rows, cols, None])
    y += expert(t, "ffn.shared_experts", x, 1)
    return expand(streams, post, comb, bf(y))


def reference(directory, only_routes, layer, previous, tokens=TOKENS):
    t = read(directory / f"block-{layer}.safetensors")
    streams, emb = block_input(directory, t, layer, previous, tokens)
    pre, post, comb = mixes(t, "hc_attn", streams)
    source = source_layer(layer)
    shared = previous["shared"] if source is not None and layer != source else None
    attn, details, shared = attention(t, rms(emb, t["attn_norm.weight"]), layer, shared)
    streams = expand(streams, post, comb, attn)
    next_pre, post, comb = mixes(t, "hc_ffn", streams)
    x = rms(bf((streams * pre[:, :, None]).sum(1)), t["ffn_norm.weight"])
    logits = x.astype(ACCUM) @ t["ffn.gate.weight"].astype(ACCUM).T
    ids, weights = route(logits, t["ffn.gate.bias"])
    print("Top six per token", ids.tolist())
    print("Required experts", np.unique(ids).tolist())
    if only_routes:
        return {"experts": ids}
    ffn = (x, streams, post, comb)
    out = expert_streams(directory, layer, t, ids, weights, *ffn)
    return {"tokens": tokens, "experts": ids, "weights": weights, "ffn": ffn,
            "attention": attn, "next_pre": next_pre, "streams": out, "shared": shared, **details}


def reference_gap(a, b):
    """Smallest possible worst-case relative L2 vs both reference vectors.

    Triangle inequality gives ||a-b|| <= error * (||a|| + ||b||).
    Equality is attained by a point on the segment between a and b.
    """
    x = np.asarray(a, dtype=np.float64).reshape(len(a), -1)
    y = np.asarray(b, dtype=np.float64).reshape(len(b), -1)
    size = np.linalg.norm(x, axis=1) + np.linalg.norm(y, axis=1)
    return np.linalg.norm(x-y, axis=1) / np.maximum(size, 1e-20)


def compare_references(directory, layers, pairwise):
    """Locate the first disjoint tolerance bounds using CPU inputs only."""
    global ACCUM, PAIRWISE_MIX
    wide = single = None
    print("CPU comparison of wide accumulation and",
          "pairwise FP32" if pairwise else "BLAS FP32")
    for layer in range(layers):
        ACCUM, PAIRWISE_MIX = np.float64, False
        wide = reference(directory, False, layer, wide)
        ACCUM, PAIRWISE_MIX = np.float32, pairwise
        single = reference(directory, False, layer, single)
        np.testing.assert_array_equal(wide["experts"], single["experts"])
        lower = reference_gap(wide["streams"], single["streams"])
        if not np.isfinite(lower).all():
            raise ValueError("nonfinite reference comparison")
        print(f"Block {layer}, token offset {lower.argmax()}, "
              f"minimum simultaneous stream error {lower.max():.6%}")
        if lower.max() > TOLERANCE:
            raise ValueError("the two CPU reference tolerances do not overlap")


def replay_input(actual, layer):
    # Isolated checks take the exact local inputs and common history
    # used by the GPU. A chained run keeps the reference's own state.
    prev = actual[layer - 1]
    result = {"streams": np.asarray(prev["streams"], dtype=np.float32).reshape(len(TOKENS), 4, -1),
              "next_pre": np.asarray(prev["next_pre"], dtype=np.float32)}
    source = source_layer(layer)
    if source is not None and layer != source:
        src = actual[source]
        positions = actual[index_source(layer - 1)]["indices"]
        history = {"compressed": np.asarray(src["compressed"], dtype=np.float32),
                   "indices": positions}
        if source == CANDIDATE_SOURCE:
            history["index_keys"] = np.asarray(src["index_keys"], dtype=np.float32)
            history["candidate_blocks"] = src["candidate_blocks"]
        result["shared"] = history
    return result


def check_shared_reports(actual):
    for layer, result in enumerate(actual):
        if (result["layer"], result["model"], result["revision"]) != (layer, REPO, REVISION):
            raise ValueError("checkpoint or layer mismatch")
        np.testing.assert_array_equal(result["tokens"], TOKENS)
        source = source_layer(layer)
        if any((k in result) != (layer == CANDIDATE_SOURCE) for k in ("candidate_blocks", "index_keys")):
            raise ValueError(f"unexpected candidate ownership at block {layer}")
        if source is None:
            if "shared_attention" in result:
                raise ValueError("local block received compressed rows")
            continue
        ratio = 1 if source == CANDIDATE_SOURCE else 2
        rows = len(TOKENS) // ratio
        entries = sum(min(i // ratio, 512) for i in range(1, len(TOKENS) + 1))
        # Every token of the four-token replay fits inside top-k, so a
        # refresh reuses every position list already resident on the GPU.
        expected = {"source_layer": source, "index_source_layer": index_source(layer),
                    "kv_rows": rows, "index_entries": entries,
                    "uploaded_bytes": rows * 288 + entries * 4 if layer == source else 0}
        if result.get("shared_attention") != expected:
            raise ValueError(f"invalid shared attention report at block {layer}")
        for field in ("compressed", "indices", "index_scores"):
            owner = source if field == "compressed" else index_source(layer)
            if (field in result) != (layer == owner):
                raise ValueError(f"unexpected {field} ownership at block {layer}")


def drift_inputs(chained, isolated):
    """Hold GPU inputs fixed except for one field from the preceding CPU block."""
    yield "isolated", isolated
    for field in ("streams", "next_pre", "shared"):
        if field in isolated:
            yield field, {**isolated, field: chained[field]}
    yield "chained", chained


def route_control(directory, actual, layer, previous):
    """Replace just the previous CPU router multipliers, never the expert inputs."""
    if "ffn" not in previous:
        return None  # The previous block was a GPU seed.
    gpu = actual[layer - 1]
    ids = previous["experts"]
    if not np.array_equal(ids, gpu["experts"]):
        return None
    t = read(directory / f"block-{layer - 1}.safetensors")
    weights = np.asarray(gpu["weights"], dtype=np.float32)
    replay = expert_streams(directory, layer - 1, t, ids, weights, *previous["ffn"])
    target = np.asarray(gpu["streams"], dtype=np.float32).reshape(replay.shape)
    print("Previous block changed stream elements before and after using GPU route weights",
          (previous["streams"] != target).sum((1, 2)).tolist(),
          (replay != target).sum((1, 2)).tolist())
    return {**previous, "streams": replay}


def diagnose(directory, actual, layer, previous):
    """Recompute attention under controlled substitutions at the first failure."""
    if layer == 0:
        print("No earlier block to substitute")
        return
    isolated = replay_input(actual, layer)
    t = read(directory / f"block-{layer}.safetensors")
    target = np.asarray(actual[layer]["attention"], dtype=np.float32)
    if "shared" in isolated:
        gpu, cpu = isolated["shared"], previous["shared"]
        print("Shared KV values changed", np.count_nonzero(cpu["compressed"] != gpu["compressed"]),
              "same index lists", cpu["indices"] == gpu["indices"])
    probes = list(drift_inputs(previous, isolated))
    control = route_control(directory, actual, layer, previous)
    if control is not None:
        probes.append(("chained_with_gpu_route_weights", control))
    print("CPU inputs substituted into GPU replay inputs, per token")
    for name, inputs in probes:
        _, emb = block_input(directory, t, layer, inputs)
        normalized = rms(emb, t["attn_norm.weight"])
        packed = quant(normalized)
        if name == "isolated":
            base_emb, base_packed = emb, packed
        result = attention(t, normalized, layer, inputs.get("shared"))[0]
        error = relative_l2(result, target)
        print(name, "changed BF16 inputs", (emb != base_emb).sum(-1).tolist(),
              "changed FP8 inputs", (packed != base_packed).sum(-1).tolist(),
              "attention error vs GPU", " ".join(f"{value:.6%}" for value in error))


def relative_l2(got, expected):
    divisor = np.linalg.norm(expected, axis=1)
    return np.linalg.norm(expected - got, axis=1) / np.maximum(divisor, 1e-20)


def head_logits(t, state):
    """Collapse the last position once, then stream the vocabulary in small batches."""
    final = state["streams"][-1].reshape(4, -1)
    x = bf((final * state["next_pre"][-1, :, None]).sum(0))
    x = rms(x, t["norm.weight"]).astype(ACCUM)
    matrix = t["head.weight"]
    logits = np.empty(len(matrix), dtype=np.float32)
    for start in range(0, len(matrix), 256):
        logits[start:start+256] = matrix[start:start+256].astype(ACCUM) @ x
    return logits


def compare_head(actual, expected, *, exact, tokens=TOKENS):
    if (actual["revision"] != REVISION or actual["model"] != REPO
            or actual["tokens"] != list(tokens)):
        raise ValueError("head checkpoint or input mismatch")
    got = np.asarray(actual["logits"], dtype=np.float32)
    if got.shape != expected.shape or not np.isfinite(got).all() or not np.isfinite(expected).all():
        raise ValueError("invalid vocabulary scores")
    winner = int(expected.argmax())
    if actual["next_token"] != winner or got.argmax() != winner:
        raise ValueError("greedy token mismatch")
    error = relative_l2(got[None], expected[None])[0]
    changed = np.count_nonzero(got != expected)
    print("Next token", winner, "logits", len(got), "unequal FP32 values", changed, "relative L2", error)
    if not np.isfinite(error) or error > TOLERANCE or (exact and changed):
        raise ValueError("vocabulary score mismatch")


def check_timing(timing, predictions, paced):
    """A resumed first prediction is not a feedback step. Never count it in the rate."""
    first = timing["first_prediction_ms"]
    steps = timing["decode_ms"]
    if (len(steps) != predictions - 1 or not np.isfinite([first, *steps]).all()
            or first < 0 or any(ms < 0 for ms in steps)):
        raise ValueError("invalid decode timings")
    rate = timing.get("decode_tokens_per_second")
    total = sum(steps)
    if paced or total == 0:
        if rate is not None:
            raise ValueError("unexpected decode rate")
    elif rate is None or not np.isclose(rate, len(steps) * 1000 / total, rtol=1e-9, atol=0):
        raise ValueError("inconsistent decode rate")


def decode_inputs(trace, prompt=TOKENS):
    """Use the emitted IDs as inputs, then check every greedy choice independently."""
    generated = trace["generated"]
    if (trace["tokens"] != list(prompt) or not generated or len(generated) != len(trace["steps"])
            or any(type(t) is not int or not 0 <= t < 129280 for t in generated)
            or 1 in generated[:-1]):
        raise ValueError("invalid greedy sequence")
    if "timing" in trace:
        check_timing(trace["timing"], len(generated), trace.get("wgpu", {}).get("dispatch_pause_ms", 0))
    tokens = list(prompt)
    for i, (token, step) in enumerate(zip(generated, trace["steps"])):
        if step["tokens"] != tokens or step["next_token"] != token:
            raise ValueError(f"invalid token feedback at step {i}")
        if len(step["layers"]) != LAYERS and (i or step["layers"]):
            raise ValueError(f"missing block outputs at step {i}")
        tokens.append(token)
    return tuple(tokens[:-1])


def compare_decode_layer(trace, layer, ref, exact):
    for i, step in enumerate(trace["steps"]):
        if not step["layers"]:
            continue  # First prediction from a saved block trace.
        pos = len(TOKENS) - 1 + i
        got = step["layers"][layer]
        fields = ("experts", "weights", "attention", "streams", "next_pre")
        expected = {k: ref[k][pos:pos+1] for k in fields}
        row = {k: [got[k]] for k in fields}
        row["tokens"] = expected["tokens"] = [ref["tokens"][pos]]
        compare(row, expected, exact=exact)


def check_decode_work(report):
    """Check a batch report without assuming a specific adapter or cache size."""
    dispatches = report["dispatches"]
    reads = report["readbacks"]
    batch = report["peak_batch_dispatches"]
    paced = report["dispatch_pause_ms"] > 0
    submits = report.get("submissions", reads)  # Older batches always mapped an output.
    waits = report.get("host_waits", reads)
    if not (0 < reads <= submits <= dispatches <= submits * batch and 1 <= batch <= (4 if paced else 8)
            and waits == (submits if paced else reads)
            and 0 < report["peak_projection_terms"] <= (8 if paced else 32) * 1024**2
            and report["readback_bytes"] >= reads * 4):
        raise ValueError("inconsistent projection batch counters")
    weights = report["weights"]
    uploaded = weights["uploaded_bytes"]
    reused = weights["reused_bytes"]
    resident = weights["resident_bytes"]
    expert_bytes = 3 * 2304 * 5120 // 32 * 17
    budget = weights["budget_bytes"]
    recycled = weights.get("expert_recycled_matrices", 0)
    if not (0 <= resident <= min(uploaded, budget) and uploaded > 0
            and budget <= weights.get("initial_budget_bytes", budget)
            and 0 <= recycled <= 3 * weights.get("expert_evictions", 0)
            and recycled % 3 == 0
            and recycled * (expert_bytes // 3) <= weights.get("expert_uploaded_bytes", 0)
            and 0 <= weights.get("expert_resident_bytes", 0) <= resident
            and 0 <= weights.get("expert_uploaded_bytes", 0) <= uploaded
            and 0 <= weights.get("expert_file_skips", 0) * expert_bytes
            <= weights.get("expert_reused_bytes", 0) <= reused
            and reused >= 0 and weights["hits"] >= 0
            and bool(weights["hits"]) == bool(reused) and (resident or not reused)):
        raise ValueError("inconsistent weight cache counters")
    print(f"{reads:,} readbacks, {waits:,} host waits, {submits:,} submissions, {dispatches:,} dispatches, "
          f"{reused / 1024**2:,.2f} MiB of weight uploads avoided "
          f"({reused / (reused + uploaded):.2%} of requested bytes)")


def compare_decoders(trace, cpu):
    """Match every recorded field without loading weights or opening a device."""
    report = trace.get("wgpu", {})
    if ("wgpu" in cpu or not report.get("adapter") or report.get("dispatches", 0) <= 0):
        raise ValueError("expected a wgpu trace and a CPU reference")
    prompt = cpu["tokens"]
    if not prompt or any(type(t) is not int or not 0 <= t < 129280 for t in prompt):
        raise ValueError("invalid CPU prompt")
    decode_inputs(cpu, prompt)
    decode_inputs(trace, prompt)
    if trace["generated"] != cpu["generated"]:
        raise ValueError("different greedy sequences")
    fields = {"experts": 6, "weights": 6, "attention": 5120, "streams": 20480, "next_pre": 4}
    blocks = 0
    for i, (got, expected) in enumerate(zip(trace["steps"], cpu["steps"])):
        if (expected["model"] != REPO or expected["revision"] != REVISION
                or len(got["layers"]) != len(expected["layers"])):
            raise ValueError(f"checkpoint or block coverage mismatch at step {i}")
        logits = np.asarray(expected["logits"], dtype=np.float32)
        if logits.shape != (129280,):
            raise ValueError("invalid CPU vocabulary shape")
        compare_head(got, logits, exact=True, tokens=expected["tokens"])
        for layer, (a, b) in enumerate(zip(got["layers"], expected["layers"])):
            for field, length in fields.items():
                values = a[field], b[field]
                if field == "experts":
                    if any(len(set(ids)) != 6 or any(type(t) is not int or not 0 <= t < 384
                                                     for t in ids) for ids in values):
                        raise ValueError("invalid expert IDs")
                left, right = (np.asarray(row, dtype=np.float32) for row in values)
                if (left.shape != (length,) or not np.isfinite(left).all()
                        or not np.array_equal(left, right)):
                    raise ValueError(f"step {i}, block {layer}, {field} mismatch")
            blocks += 1
    if "readbacks" in report:  # Older traces contain only the dispatch count.
        check_decode_work(report)
    print(report["adapter"], "matched CPU on", blocks, "blocks and", len(cpu["steps"]), "predictions")


def check_decode(directory, trace, exact):
    # Unlike the Rust decoder, compute every position simultaneously with
    # the full causal mask. No stored KV, activations or routes are reused.
    tokens = decode_inputs(trace)
    ref = None
    for layer in range(LAYERS):
        print("Layer", layer)
        ref = reference(directory, False, layer, ref, tokens)
        compare_decode_layer(trace, layer, ref, exact)
    t = read(directory / HEAD_FILE, mapped=True)
    for i, step in enumerate(trace["steps"]):
        end = len(TOKENS) + i
        prefix = {k: ref[k][:end] for k in ("streams", "next_pre")}
        compare_head(step, head_logits(t, prefix), exact=exact, tokens=tokens[:end])


def main():
    global ACCUM, PAIRWISE_MIX, WIDE_QK, ORDERED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("artifacts/deepseek41"))
    parser.add_argument("--routes-only", action="store_true")
    parser.add_argument("--output", type=Path, help="JSON from deepseek-block --output")
    parser.add_argument("--decode", type=Path, help="check deepseek-decode --output against a full causal pass")
    parser.add_argument("--cpu-reference", type=Path,
                        help="compare --decode wgpu output exactly to a Rust CPU trace, without weights")
    parser.add_argument("--head", type=Path, help="also check JSON from deepseek-head --output")
    parser.add_argument("--layers", type=int, choices=range(1, LAYERS + 1), default=LAYERS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pairwise-fp32", action="store_true", help="use FP32 with pairwise mHC reduction")
    mode.add_argument("--fp32", action="store_true", help="use the original host BLAS FP32 dot products")
    parser.add_argument("--from-block", type=int, default=0, choices=range(LAYERS),
                        help="seed the reference once with the GPU inputs of this block")
    parser.add_argument("--isolate", action="store_true",
                        help="start each block from the preceding Rust output")
    parser.add_argument("--exact", action="store_true",
                        help="also require equality after round-tripping JSON values to FP32")
    parser.add_argument("--ordered", action="store_true",
                        help="round activation functions to FP32 and follow the model's reduction and scaling order")
    parser.add_argument("--wide-qk", action="store_true",
                        help="accumulate query/key dots in FP64, then round to FP32 before scaling")
    parser.add_argument("--diagnose", action="store_true",
                        help="at the first chained failure substitute each CPU input separately")
    parser.add_argument("--compare-references", action="store_true",
                        help="compare the chosen FP32 reference with FP64 without GPU output")
    args = parser.parse_args()
    ORDERED = args.ordered
    if ORDERED:
        print("Ordered attention, Engram, mixing and expert operations")
    WIDE_QK = args.wide_qk
    if WIDE_QK:
        print("Attention QK reduction in FP64")
    if args.cpu_reference and not args.decode:
        parser.error("--cpu-reference requires --decode")
    if args.decode:
        if (args.output or args.head or args.layers != LAYERS or args.routes_only or args.from_block
                or args.isolate or args.compare_references or args.diagnose or args.fp32 or args.pairwise_fp32):
            parser.error("--decode requires a complete wide CPU comparison")
        trace = json.loads(args.decode.read_text())
        if args.cpu_reference:
            if args.ordered or args.wide_qk:
                parser.error("--ordered and --wide-qk apply only to the NumPy reference")
            compare_decoders(trace, json.loads(args.cpu_reference.read_text()))
        else:
            check_decode(args.dir, trace, args.exact)
        return
    if args.exact and not args.output:
        parser.error("--exact requires --output")
    if args.head and (not args.output or args.routes_only or args.layers != LAYERS):
        parser.error("--head needs a complete block replay with --output")
    if args.diagnose and (not args.output or args.isolate or args.routes_only):
        parser.error("--diagnose requires a chained comparison with --output")
    if args.compare_references:
        if args.output or args.isolate or args.from_block or args.routes_only or not (args.fp32 or args.pairwise_fp32):
            parser.error("use --compare-references with --fp32 or --pairwise-fp32 only")
        compare_references(args.dir, args.layers, args.pairwise_fp32)
        return
    PAIRWISE_MIX = args.pairwise_fp32
    ACCUM = np.float32 if args.fp32 or PAIRWISE_MIX else np.float64
    print("Reference", ACCUM.__name__, "pairwise mHC" if PAIRWISE_MIX else "BLAS mHC",
          "isolated" if args.isolate else "chained")
    if (args.from_block or args.isolate) and not args.output:
        parser.error("--from-block and --isolate need --output")
    if args.from_block >= args.layers:
        parser.error("--from-block must be less than --layers")
    if not args.routes_only and not args.output:
        parser.error("provide --output from the Rust run or use --routes-only")
    actual = json.loads(args.output.read_text()) if args.output else None
    if actual is not None and len(actual) != args.layers:
        parser.error("layer count differs from Rust output")
    if actual is not None:
        check_shared_reports(actual)
    ref = None
    for layer in range(args.from_block, args.layers):
        print("Layer", layer)
        if layer and (args.isolate or layer == args.from_block):
            ref = replay_input(actual, layer)
        routes = args.routes_only and layer == args.layers - 1
        previous = ref
        ref = reference(args.dir, routes, layer, previous)
        if actual is not None and not routes:
            try:
                compare(actual[layer], ref, exact=args.exact)
            except (AssertionError, ValueError):
                if args.diagnose:
                    diagnose(args.dir, actual, layer, previous)
                raise
    if args.head:
        tensors = read(args.dir / HEAD_FILE, mapped=True)
        if tensors["head.weight"].shape != (129280, 5120) or tensors["norm.weight"].shape != (5120,):
            raise ValueError("invalid DeepSeek head shape")
        compare_head(json.loads(args.head.read_text()), head_logits(tensors, ref), exact=args.exact)


def compare(actual, ref, *, exact=False):
    for name in ["tokens", "experts"]:
        np.testing.assert_array_equal(actual[name], ref[name])
    failed = []
    unequal = {}
    fields = ["weights", "attention", "next_pre", "streams"]
    if "indices" in ref:
        if actual["indices"] != ref["indices"]:
            raise ValueError("selected compressed positions differ")
        fields.append("index_scores")
        fields.extend(k for k in ("compressed", "index_keys") if k in ref)
        if "candidate_blocks" in ref and actual["candidate_blocks"] != ref["candidate_blocks"]:
            raise ValueError("candidate blocks differ")
    for name in fields:
        if name == "index_scores":
            if list(map(len, actual[name])) != list(map(len, ref[name])):
                raise ValueError("incorrect number of visible keys")
            expected = np.concatenate(ref[name])[:, None]
            got = np.concatenate(actual[name])[:, None]
        else:
            expected = ref[name].reshape(len(ref[name]), -1)
            got = np.asarray(actual[name]).reshape(expected.shape)
        if exact:
            # JSON stores Rust f32 values as short decimal literals. Check
            # equality at the original precision in addition to relative L2.
            count = np.count_nonzero(got.astype(np.float32) != expected.astype(np.float32))
            print(name, "unequal FP32 values", int(count))
            if count:
                unequal[name] = int(count)
        err = relative_l2(got, expected)
        print(name, "max relative L2", float(err.max()))
        if not np.all(np.isfinite(err)) or err.max() > TOLERANCE:
            failed.append(name)
    if failed:
        raise ValueError(f"relative L2 exceeds 0.5% for {failed}")
    if unequal:
        raise ValueError(f"unequal FP32 values {unequal}")


if __name__ == "__main__":
    main()
