"""Extract layer 0, expert 0 from the pinned upstream checkpoint using HTTP ranges."""

import argparse
import json
import os
from pathlib import Path
import struct
import tempfile
from urllib.request import Request, urlopen


REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
PREFIX = "model.language_model.layers.0.mlp.experts."


def read_range(file, start, length):
    end = start + length - 1
    # Distinguish CDN redirects which are signed for a particular byte range.
    request = Request(f"{BASE}/{file}?slice={start}-{end}",
                      headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=90) as response:
        expected = f"bytes {start}-{end}/"
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
            raise ValueError(f"server did not return the requested range for {file}")
        data = response.read(length + 1)
        if len(data) != length:
            raise ValueError(f"short range in {file}")
        return data


def first_expert(index, name, shape):
    key = PREFIX + name
    shard = index[key]
    header_len, = struct.unpack("<Q", read_range(shard, 0, 8))
    if not 0 < header_len <= 16 * 1024 * 1024:
        raise ValueError(f"invalid safetensors header size in {shard}")
    tensor = json.loads(read_range(shard, 8, header_len))[key]
    if tensor["dtype"] != "BF16" or tensor["shape"] != [256, *shape]:
        raise ValueError(f"unexpected {key} layout: {tensor}")
    start, end = tensor["data_offsets"]
    size = shape[0] * shape[1] * 2
    if end - start != 256 * size:
        raise ValueError(f"invalid tensor offsets for {key}")
    return read_range(shard, 8 + header_len + start, size)


def fetch(output):
    with urlopen(f"{BASE}/model.safetensors.index.json", timeout=60) as response:
        index = json.load(response)["weight_map"]
    gate_up = first_expert(index, "gate_up_proj", [1024, 2048])
    down = first_expert(index, "down_proj", [2048, 512])
    split = len(gate_up) // 2
    sections = [("gate", [512, 2048], gate_up[:split]),
                ("up", [512, 2048], gate_up[split:]),
                ("down", [2048, 512], down)]
    header = {"__metadata__": {"source": REPO, "revision": REVISION, "layer": "0", "expert": "0"}}
    offset = 0
    for key, shape, data in sections:
        header[key] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
    path = Path(temp.name)
    try:
        with temp:
            temp.write(struct.pack("<Q", len(encoded)) + encoded)
            for _, _, data in sections:
                temp.write(data)
        os.replace(path, output)
    finally:
        path.unlink(missing_ok=True)
    print(f"{output}: {offset:,} BF16 weight bytes from {REPO} at {REVISION}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/qwen4-expert.safetensors"))
    fetch(parser.parse_args().output)
