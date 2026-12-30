"""Lower a pinned TinyStories ZIP or the same tensor schema in safetensors to tiny::Weights."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import zipfile

PT_SHA256 = "eec953f9d0f139e894ef8996302680e64b24813c7a98425424f5c85f7cf4abb1"
PACKED_SIZE = 260032 * 4

# Native order from tiny/cpu.hpp. Each model field spans all five layers.
# The first column identifies its ZIP storage in layer 0 of the audited checkpoint.
FIELDS = [
    (8, "attention_norm", [64]),
    (1, "attention.wq", [64, 64]),
    (2, "attention.wk", [32, 64]),
    (3, "attention.wv", [32, 64]),
    (4, "attention.wo", [64, 64]),
    (9, "ffn_norm", [64]),
    (5, "feed_forward.w1", [172, 64]),
    (6, "feed_forward.w2", [64, 172]),
    (7, "feed_forward.w3", [172, 64]),
]


def layout():
    yield "tok_embeddings.weight", [512, 64], 0
    for storage, field, shape in FIELDS:
        for layer in range(5):
            yield f"layers.{layer}.{field}.weight", shape, storage + 9 * layer
    yield "norm.weight", [64], 46


def from_pt(data):
    # Only these exact bytes have this storage map. Never deserialize data.pkl.
    if hashlib.sha256(data).hexdigest() != PT_SHA256:
        raise ValueError("unsupported .pt checksum")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if z.read("ckpt_model/byteorder") != b"little":
            raise ValueError("unexpected byte order")
        return {name: z.read(f"ckpt_model/data/{index}") for name, _, index in layout()}


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate safetensors key")
    return obj


def from_safetensors(data):
    # One tightly packed FP32 file with the original parameter names.
    if len(data) < 8:
        raise ValueError("truncated header")
    n, = struct.unpack_from("<Q", data)
    if n > 65536 or len(data) != 8 + n + PACKED_SIZE:
        raise ValueError("invalid header or payload size")
    header = json.loads(data[8:8+n].decode("utf-8"), object_pairs_hook=unique)
    expected = {name: shape for name, shape, _ in layout()}
    if not isinstance(header, dict) or header.keys() - {"__metadata__"} != expected.keys():
        raise ValueError("unexpected tensor names")
    cursor = 0
    tensors = {}
    entries = []
    for name, shape in expected.items():
        desc = header[name]
        if (not isinstance(desc, dict) or desc.get("dtype") != "F32"
                or desc.get("shape") != shape or any(type(x) is not int for x in desc["shape"])):
            raise ValueError(f"wrong dtype or shape for {name}")
        bounds = desc.get("data_offsets")
        if not isinstance(bounds, list) or len(bounds) != 2 or any(type(x) is not int for x in bounds):
            raise ValueError(f"invalid offsets for {name}")
        entries.append((*bounds, name))
    for start, end, name in sorted(entries):
        if start != cursor or end - start != 4 * math.prod(expected[name]):
            raise ValueError(f"invalid extent for {name}")
        tensors[name] = data[8+n+start:8+n+end]
        cursor = end
    return tensors


def pack(tensors):
    out = bytearray()
    for name, shape, _ in layout():
        block = tensors[name]
        if len(block) != math.prod(shape) * 4:
            raise ValueError(f"wrong size for {name}")
        out.extend(block)
    if len(out) != PACKED_SIZE:
        raise ValueError("weight layout size mismatch")
    return bytes(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    loader = {".pt": from_pt, ".safetensors": from_safetensors}.get(args.source.suffix)
    if not loader or args.source.stat().st_size > PACKED_SIZE + 65544:
        parser.error("expected stories260K.pt or its single-file FP32 safetensors schema")
    if args.source.resolve() == args.destination.resolve():
        parser.error("source and destination must differ")
    result = pack(loader(args.source.read_bytes()))
    args.destination.write_bytes(result)
    print(f"Packed {len(result)} bytes sha256={hashlib.sha256(result).hexdigest()}")
