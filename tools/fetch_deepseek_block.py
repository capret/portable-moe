"""Download DeepSeek-V4.1-Flash-1017 replay fixtures using HTTP ranges.

The fixture stores the original tensor names, dtypes and bytes. Only token and Engram
embeddings are sliced into named rows. No CUDA installation or model code runs.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from math import isqrt
import re
from pathlib import Path
import struct
import tempfile
import time
from urllib.request import Request, urlopen

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
TOKENS = (0, 19923, 2058, 3)  # BOS, Hello, space + world, !
# Union of observed CPU and GPU routes for this replay. The runtime scores all 384.
EXPERTS = (
    (104, 124, 152, 155, 198, 206, 209, 215, 231, 236, 242, 250, 254, 256, 275, 277, 340),
    (7, 36, 49, 73, 78, 80, 101, 105, 144, 194, 227, 310, 334, 348, 349, 355, 362, 369, 382),
    (44, 85, 90, 102, 202, 217, 218, 222, 228, 284, 313, 323, 348, 353, 365),
    (54, 65, 100, 123, 141, 178, 200, 205, 222, 232, 247, 256, 270, 273, 282, 307, 330, 332, 343, 368, 378),
    (16, 19, 44, 59, 67, 112, 127, 139, 178, 188, 193, 255, 287, 306, 317, 325, 343, 358),
    (5, 37, 44, 51, 55, 83, 95, 98, 109, 150, 160, 169, 176, 211, 226, 237, 262, 304, 345),
    (37, 58, 61, 75, 111, 130, 243, 257, 258, 259, 298, 318, 322, 323, 339, 359, 368, 376),
    (4, 6, 13, 30, 35, 51, 72, 81, 141, 171, 189, 211, 213, 250, 294, 304, 336, 357),
    (84, 89, 112, 113, 157, 213, 237, 270, 294, 299, 301, 302, 304, 314, 322, 331, 333, 349, 350, 361, 373),
    (23, 25, 35, 46, 63, 66, 80, 83, 93, 105, 108, 171, 209, 221, 224, 303, 306),
    (32, 36, 43, 102, 112, 136, 203, 211, 239, 266, 269, 281, 292, 323, 328, 332, 352, 354, 359),
    (13, 14, 30, 31, 68, 79, 89, 128, 165, 167, 174, 213, 226, 240, 241, 264, 270, 295, 343, 367),
    (23, 55, 71, 83, 122, 128, 132, 133, 144, 153, 154, 202, 271, 305, 313, 318, 324, 364, 374),
    (38, 67, 75, 96, 108, 111, 123, 125, 182, 211, 221, 226, 233, 300, 313, 331, 354, 375),
    (12, 33, 60, 88, 96, 118, 150, 169, 172, 187, 199, 221, 223, 266, 274, 276, 291, 297, 320, 363, 379, 380),
    (19, 39, 70, 83, 85, 89, 109, 143, 194, 197, 221, 229, 242, 258, 291, 294, 318, 355, 371),
    (3, 6, 21, 23, 29, 95, 117, 118, 160, 175, 188, 191, 202, 209, 250, 251, 284, 347, 375, 378),
    (0, 9, 40, 43, 78, 108, 146, 152, 212, 265, 274, 311, 329, 356, 357, 378, 379),
    (18, 108, 123, 147, 148, 220, 231, 307, 312, 314, 325, 343, 350, 354, 359, 375),
    (5, 14, 32, 39, 98, 99, 100, 103, 130, 137, 147, 148, 188, 227, 259, 313, 325, 362, 367, 370),
    (3, 80, 86, 103, 105, 156, 180, 185, 229, 237, 276, 278, 300, 334, 338, 353, 357, 375, 380),
    (10, 21, 23, 29, 61, 79, 91, 95, 105, 107, 161, 164, 170, 193, 214, 258, 266, 315, 320, 377, 378),
    (42, 80, 81, 113, 120, 121, 148, 163, 183, 189, 280, 288, 289, 296, 321, 330, 333, 345),
    (37, 54, 67, 98, 104, 145, 160, 165, 167, 182, 188, 189, 239, 251, 268, 274, 290, 378),
    (12, 73, 77, 86, 100, 112, 123, 127, 158, 168, 171, 181, 197, 204, 212, 213, 215, 224, 245, 255, 271, 283, 339),
    (0, 55, 82, 115, 119, 130, 131, 134, 158, 239, 244, 247, 276, 299, 303, 315, 326),
    (39, 40, 78, 79, 82, 126, 157, 170, 179, 217, 249, 277, 286, 302, 324, 347, 349, 357, 361),
    (16, 22, 39, 49, 54, 64, 87, 103, 136, 171, 174, 223, 249, 256, 279, 293, 305, 380),
    (7, 11, 16, 19, 25, 46, 58, 107, 109, 115, 154, 183, 184, 188, 287, 345, 382, 383),
    (31, 35, 45, 55, 66, 80, 91, 119, 133, 156, 190, 205, 227, 243, 257, 260, 300, 330, 379),
    (13, 50, 63, 78, 90, 123, 125, 151, 165, 173, 204, 205, 221, 235, 259, 278, 305, 322, 327),
    (4, 62, 75, 84, 86, 87, 111, 141, 162, 167, 173, 208, 217, 280, 285, 290, 295, 303, 325, 370, 383),
    (5, 19, 34, 40, 45, 46, 50, 52, 101, 132, 149, 164, 183, 184, 249, 253, 258, 355, 361, 368),
    (30, 48, 56, 66, 79, 84, 115, 119, 138, 161, 180, 199, 203, 223, 224, 236, 237, 254, 286, 307, 315, 325, 332, 371),
    (7, 45, 61, 96, 112, 131, 148, 154, 166, 188, 230, 251, 256, 262, 291, 324, 325, 344, 351, 361),
    (4, 6, 15, 17, 51, 54, 109, 133, 135, 159, 160, 169, 171, 199, 235, 259, 286, 305, 316, 333, 364),
    (9, 22, 24, 41, 43, 94, 111, 114, 123, 126, 171, 186, 215, 221, 232, 249, 278, 336, 366, 370),
    (42, 59, 64, 68, 94, 115, 119, 127, 131, 161, 230, 247, 252, 272, 290, 308, 313, 344, 355),
    (0, 16, 35, 67, 79, 100, 119, 134, 154, 173, 182, 199, 220, 239, 283, 295, 299, 310, 316, 326, 344, 383),
    (14, 27, 44, 58, 70, 94, 99, 106, 120, 130, 149, 155, 173, 174, 197, 215, 221, 268, 302, 322, 329, 343),
)
# Additional inputs and previously absent expert slices for the greedy fixture.
DECODE_INPUTS = (513, 14980, 369, 3122)
# Each input adds only the previously absent expert IDs, in layer order.
DECODE_GROUPS = (
    (  # 513
        (41, 111, 318), (120, 318, 343), (18, 27), (53, 271, 359),
        (38, 51), (104, 225, 293), (10, 82, 184), (73, 194, 320, 359),
        (139, 171, 247), (20, 318), (126,), (171, 284),
        (148, 245, 383), (7, 332, 357), (4, 195), (49, 212, 357),
        (121, 148), (69, 172, 207), (39, 59, 344), (3, 251),
        (16, 81, 224), (227, 255, 298, 356), (198,), (206, 247),
        (23, 28, 130, 143), (5, 170, 362), (19, 121, 131, 201), (108, 211, 297, 366),
        (64, 119, 211), (54, 100, 109, 116, 342), (21, 66, 120, 177, 258, 275), (144, 156, 199, 323),
        (98, 292), (174, 201, 234, 257), (31, 319, 334), (22, 55, 154, 231, 242, 273),
        (14, 71, 135, 315, 348), (163, 298, 325, 328), (24, 33, 55, 56, 97), (20, 334),
    ),
    (  # 14980
        (66, 258), (8, 143, 367), (98, 181), (39, 290),
        (68, 124, 355), (88, 137, 380), (304,), (90, 101, 198, 309),
        (203, 278), (189, 366), (66,), (60, 187),
        (97, 352, 369), (196, 329), (178,), (90, 148, 205),
        (235, 238, 310), (331,), (191, 365), (0, 350, 361),
        (58, 369), (186, 239, 348), (301,), (115, 155, 243, 260),
        (35, 221, 382), (309, 344), (), (359,),
        (235, 334, 354), (263, 302), (61, 164, 232), (58, 250),
        (65,), (19, 81), (27, 156, 232, 237), (11, 64, 232, 383),
        (28, 62, 367), (28, 31, 112, 174, 243), (23, 70, 71, 123, 139, 159), (8, 144, 250, 349),
    ),
    (  # 369
        (73, 115, 273, 356), (333, 340), (132,), (102, 180),
        (90, 137, 220, 337), (312, 342), (301,), (38, 319),
        (13,), (190, 198), (141, 275), (32, 186, 234, 352),
        (350, 361), (134, 172, 184), (), (32, 292, 311, 324),
        (134, 140, 266), (79, 304), (94, 309), (56, 269, 343),
        (1, 44, 95), (167, 172, 178, 342), (227,), (34, 173, 183, 236),
        (266, 296), (221, 230, 234), (164, 308, 355, 374), (99, 273),
        (29, 260, 289), (345,), (83, 106, 241, 300), (145, 180),
        (), (75, 94, 137), (16, 130, 331), (130, 247),
        (58, 253, 268), (60, 142, 311), (87, 149, 251, 346), (1, 83, 331, 351, 356, 362),
    ),
    (  # 3122
        (269, 288), (55, 104, 114), (86, 184), (76, 190),
        (), (120, 253), (51, 245), (24, 231),
        (25, 206, 250), (170,), (), (301,),
        (113, 201, 370), (236, 335), (7,), (2, 246, 248, 249, 266),
        (), (), (247, 293), (123, 207, 230),
        (), (55, 56, 292), (341, 353), (5, 14, 287),
        (277, 311), (47,), (237, 264, 266, 362, 377), (133, 308, 327, 371),
        (3, 34, 69, 94), (37, 252, 366), (36, 127, 342, 380), (124, 213, 255, 261, 267),
        (60, 103, 128, 274), (46, 61, 298, 314, 340), (101, 245, 337), (50, 68, 277, 325, 340),
        (74, 108, 242, 342, 343), (36, 38, 46, 194, 259, 295), (25, 58, 189, 323, 350, 352), (13, 21, 49, 133, 306, 370),
    ),
)
# Text layer -> (original table shard, row count), in prime allocation order.
ENGRAM = {1: (47, 384006168), 14: (48, 384016682)}
CHUNK = 8 << 20
HEAD_FILE = "model-00043-of-00048.safetensors"
HEAD_BYTES = 1_323_837_624


def verify(path, name=None):
    """Check fixture bytes before publishing a download or reusing it offline."""
    manifest = Path(__file__).with_name("deepseek41.sha256")
    expected = {n: digest for digest, n in
                (line.split() for line in manifest.read_text().splitlines())}
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            sha.update(block)
    if sha.hexdigest() != expected[name or path.name]:
        raise ValueError(f"SHA-256 mismatch for {name or path}. Check the file before retrying.")


def read_range(shard, start, size):
    end = start + size - 1
    if size < 1 or size > CHUNK or start < 0:
        raise ValueError("invalid byte range")
    for retry in range(5):
        req = Request(f"{BASE}/model-{shard:05d}-of-00048.safetensors?s={start}-{end}&r={retry}",
                      headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        try:
            with urlopen(req, timeout=75) as r:
                if r.status != 206 or not r.headers.get("Content-Range", "").startswith(
                        f"bytes {start}-{end}/"):
                    raise ValueError("server did not honor the requested byte range")
                data = r.read(size + 1)
                if len(data) != size:
                    raise OSError("short read")
                return data
        except OSError:
            if retry == 4:
                raise
            time.sleep(2 ** retry)


@lru_cache(maxsize=4)
def header(shard):
    prefix = read_range(shard, 0, 512 << 10)
    size, = struct.unpack_from("<Q", prefix)
    if not 0 < size <= len(prefix) - 8:
        raise ValueError("unexpected tensor header size")
    return 8 + size, json.loads(prefix[8:8 + size])


def tensor(shard, base, layout, name, token=None):
    entry = layout[name]
    start, end = entry["data_offsets"]
    shape = entry["shape"]
    if token is not None:
        if shape != [129280, 5120] or entry["dtype"] != "BF16" or end - start != 129280 * 10240:
            raise ValueError("unexpected token embedding geometry")
        shape = [5120]
        name = f"embed.{token}.weight"
        start += token * 10240
        end = start + 10240
    if not 0 < end - start <= 160 << 20:
        raise ValueError(f"unexpected tensor size for {name}")
    return name, entry["dtype"], shape, shard, base + start, end - start


def write_slice(path, tensors, workers, layer):
    meta = {"__metadata__": {"source": REPO, "revision": REVISION, "layer": str(layer)}}
    jobs = []
    offset = 0
    for name, dtype, shape, shard, pos, size in sorted(tensors):
        meta[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        for i in range(0, size, CHUNK):
            jobs.append((offset + i, shard, pos + i, min(CHUNK, size - i)))
        offset += size
    encoded = json.dumps(meta, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    write_ranges(path, jobs, workers, offset, struct.pack("<Q", len(encoded)) + encoded)


def fetch_head(directory, workers):
    """Shard 43 contains just norm.weight and head.weight. Keep its original bytes."""
    path = directory / HEAD_FILE
    if path.exists():
        verify(path)
        return
    jobs = [(i, 43, i, min(CHUNK, HEAD_BYTES - i)) for i in range(0, HEAD_BYTES, CHUNK)]
    write_ranges(path, jobs, workers, HEAD_BYTES)


def write_ranges(path, jobs, workers, size, prefix=b""):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        file.write(prefix)
        file.truncate(len(prefix) + size)

    def download(job):
        out, shard, pos, count = job
        data = read_range(shard, pos, count)
        with temp.open("r+b") as f:
            f.seek(len(prefix) + out)
            f.write(data)

    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(download, jobs))
        verify(temp, path.name)
        os.replace(temp, path)
        print(f"{path}  {len(prefix) + size:,} bytes", flush=True)
    finally:
        temp.unlink(missing_ok=True)


def token_map(directory):
    """Normalize the pinned tokenizer once for the Rust runtime."""
    import numpy as np

    output = directory / "engram-map.bin"
    if output.exists():
        verify(output)
        return np.fromfile(output, dtype="<u4")

    from tokenizers import Tokenizer, normalizers

    path = directory / "tokenizer.json"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(f"{BASE}/tokenizer.json", timeout=75) as r:
            data = r.read(8 << 20)
    if hashlib.sha256(data).hexdigest() != "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b":
        raise ValueError("unexpected tokenizer")
    if not path.exists():
        path.write_bytes(data)
    tok = Tokenizer.from_file(str(path))
    normal = normalizers.Sequence([normalizers.NFKC(), normalizers.NFD(),
                                   normalizers.StripAccents(), normalizers.Lowercase()])
    keys = {}
    vocab = np.empty(tok.get_vocab_size(), dtype="<u4")
    for i in range(len(vocab)):
        raw = tok.decode([i], skip_special_tokens=False)
        key = re.sub(r"[ \t\r\n]+", " ", normal.normalize_str(raw))
        key = key if key == " " else key.strip() or raw
        if "\ufffd" in raw:
            key = tok.id_to_token(i)
        vocab[i] = keys.setdefault(key, len(keys))
    if len(vocab) != 129280 or len(keys) != 99092:
        raise ValueError(f"unexpected Engram vocabulary {len(vocab)} -> {len(keys)}")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as file:
        temp = Path(file.name)
        file.write(vocab.tobytes())
    try:
        verify(temp, output.name)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return vocab


def engram_rows(vocab, layer, tokens=TOKENS):
    """The second table continues the prime sequence but starts at row zero."""
    import numpy as np
    slot = list(ENGRAM).index(layer)
    rng = np.random.default_rng(10007 * layer)
    factors = 2 * rng.integers(0, (2**63 - 1) // 99092 // 2, 4, dtype=np.int64) + 1
    primes = [n for n in range(16000001, 16002000, 2)
              if all(n % i for i in range(3, isqrt(n) + 1, 2))][24 * slot:24 * (slot + 1)]
    if sum(primes) != ENGRAM[layer][1]:
        raise ValueError("bad Engram table geometry")
    ids = np.pad(vocab[list(tokens)], (3, 0), constant_values=vocab[2])
    history = np.lib.stride_tricks.sliding_window_view(ids, 4)[:, ::-1]
    hashes = np.bitwise_xor.accumulate(history * factors, axis=1)[:, 1:]
    return np.repeat(hashes, 8, axis=1) % primes + np.cumsum([0, *primes[:-1]])


def engram_tensors(directory, layer, extra_prefix=None):
    shard, row_count = ENGRAM[layer]
    vocab = token_map(directory)
    if extra_prefix is None:
        rows = sorted(set(engram_rows(vocab, layer).ravel().tolist()))
    else:
        rows = sorted(set(engram_rows(vocab, layer, extra_prefix)[-1].tolist()))
    base, layout = header(shard)
    for key in layout:
        if not key.startswith(f"layers.{layer}.engram."):
            continue
        if ".embed." not in key:
            if extra_prefix is None:
                yield tensor(shard, base, layout, key)
            continue
        entry = layout[key]
        start, end = entry["data_offsets"]
        count, width = entry["shape"]
        if count != row_count or width not in (8, 256) or end - start != count * width:
            raise ValueError("unexpected Engram table")
        for i in rows:
            name = key.replace(".embed.", f".embed.{i}.")
            yield name, entry["dtype"], [width], shard, base + start + i * width, width


def fetch_expert(directory, layer, expert, workers):
    output = directory / f"expert-{layer}-{expert}.safetensors"
    if output.exists():
        verify(output)
        return
    shard = layer + 3
    base, layout = header(shard)
    prefix = f"layers.{layer}.ffn.experts.{expert}."
    tensors = [tensor(shard, base, layout, prefix + w + "." + part)
               for w in ("w1", "w2", "w3") for part in ("weight", "scale")]
    write_slice(output, tensors, workers, layer)


def decode_experts(predictions):
    if not 2 <= predictions <= len(DECODE_INPUTS) + 1:
        raise ValueError("unsupported fixture length")
    return tuple(tuple(sorted(i for group in layer for i in group))
                 for layer in zip(*DECODE_GROUPS[:predictions - 1]))


def fetch_decode(directory, workers, predictions=2):
    required = decode_experts(predictions)
    # The CPU and GPU execution paths never import these fixture IDs.
    for pos, token in enumerate(DECODE_INPUTS[:predictions - 1], len(TOKENS)):
        prefix = (TOKENS + DECODE_INPUTS)[:pos + 1]
        for layer in (0, *ENGRAM):
            output = directory / f"extra-{layer}-{pos}.safetensors"
            if output.exists():
                verify(output)
                continue
            if layer == 0:
                base, layout = header(2)
                tensors = [tensor(2, base, layout, "embed.weight", token)]
            else:
                tensors = list(engram_tensors(directory, layer, prefix))
            write_slice(output, tensors, workers, layer)
    for layer, experts in enumerate(required):
        for expert in experts:
            fetch_expert(directory, layer, expert, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("artifacts/deepseek41"))
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    parser.add_argument("--decode-tokens", type=int, choices=range(2, len(DECODE_INPUTS) + 2),
                        help="Number of greedy predictions to prepare with --decode-only (default 2)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base-only", action="store_true")
    mode.add_argument("--decode-only", action="store_true",
                      help="Fetch just the supplemental embeddings, Engram rows and routed experts")
    mode.add_argument("--head-only", action="store_true",
                      help="Download just the optional final RMS norm and vocabulary projection")
    parser.add_argument("--layers", type=int, choices=range(1, len(EXPERTS) + 1), default=len(EXPERTS))
    args = parser.parse_args()
    if args.decode_tokens is not None and not args.decode_only:
        parser.error("--decode-tokens requires --decode-only")
    args.dir.mkdir(parents=True, exist_ok=True)
    if args.decode_only:
        fetch_decode(args.dir, args.workers, args.decode_tokens or 2)
        print("Verified DeepSeek decoding slices in", args.dir)
        return
    if args.head_only:
        fetch_head(args.dir, args.workers)
        print("Verified DeepSeek output weights in", args.dir)
        return
    for layer in range(args.layers):
        shard = 3 + layer
        output = args.dir / f"block-{layer}.safetensors"
        if output.exists():
            verify(output)
        else:
            base, layout = header(shard)
            tensors = [tensor(shard, base, layout, key) for key in layout
                       if key.startswith(f"layers.{layer}.") and ".experts." not in key]
            if layer == 0:
                emb_base, emb = header(2)
                tensors.extend(tensor(2, emb_base, emb, "embed.weight", t) for t in TOKENS)
            write_slice(output, tensors, args.workers, layer)
        if layer in ENGRAM:
            output = args.dir / f"engram-{layer}.safetensors"
            if not output.exists():
                write_slice(output, list(engram_tensors(args.dir, layer)), args.workers, layer)
            else:
                verify(output)
                if (args.dir / "engram-map.bin").exists():
                    verify(args.dir / "engram-map.bin")
                else:
                    token_map(args.dir)
        if args.base_only:
            continue
        for expert in EXPERTS[layer]:
            fetch_expert(args.dir, layer, expert, args.workers)
    print(f"Verified DeepSeek checkpoint slices in {args.dir}")


if __name__ == "__main__":
    main()
