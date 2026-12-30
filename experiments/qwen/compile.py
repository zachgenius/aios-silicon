"""Compile the pinned Qwen3 graph to BF16 or groupwise Q8/Q4 and static bindings."""
import argparse
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct

SOURCE = Path("models/qwen3")
DEST = Path("build/qwen")
HASHES = {name: digest for digest, name in
          (line.split() for line in Path(__file__).with_name("SHA256SUMS").read_text().splitlines())}
D, H, V, N = 1024, 3072, 151936, 28
# Fields in a layer are consecutive. Q/K/V and gate/up share a single matvec.
LAYER = (
    ("input", "input_layernorm", [D]),
    ("qkv", "self_attn.q_proj", [2048, D]),
    (None, "self_attn.k_proj", [D, D]),
    (None, "self_attn.v_proj", [D, D]),
    ("qnorm", "self_attn.q_norm", [128]),
    ("knorm", "self_attn.k_norm", [128]),
    ("out", "self_attn.o_proj", [D, 2048]),
    ("post", "post_attention_layernorm", [D]),
    ("gate_up", "mlp.gate_proj", [H, D]),
    (None, "mlp.up_proj", [H, D]),
    ("down", "mlp.down_proj", [D, H]),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for name, value in pairs:
        require(name not in result, f"duplicate key {name}")
        result[name] = value
    return result


def schema():
    result = {"model.embed_tokens.weight": [V, D], "lm_head.weight": [V, D],
              "model.norm.weight": [D]}
    for i in range(N):
        for _, name, dims in LAYER:
            result[f"model.layers.{i}.{name}.weight"] = dims
    return result


def validate(header, size):
    require(set(header) == set(schema()) | {"__metadata__"}, "tensor set mismatch")
    spans = []
    for key, shape in schema().items():
        item = header[key]
        require(item["dtype"] == "BF16" and item["shape"] == shape, f"schema mismatch {key}")
        a, b = item["data_offsets"]
        require(type(a) is int and type(b) is int and 0 <= a < b <= size and
                b-a == 2 * math.prod(shape), f"invalid span {key}")
        spans.append((a, b))
    end = 0
    for a, b in sorted(spans):
        require(a == end, "overlap or hole")
        end = b
    require(end == size, "unexpected trailing data")


# Bit positions are also used by the two native backends. Fused matrices
# must have a single row layout, including all three QKV projections.
FAMILIES = {"embed_tokens": 1, "q_proj": 2, "k_proj": 2, "v_proj": 2,
            "o_proj": 4, "gate_proj": 8, "up_proj": 8, "down_proj": 16}


def compile_image(data, dest, bits=16, mask=None, policy=None, sensitivity=False):
    require(bits in (4,8,16), "unsupported precision")
    require(not sensitivity or policy is not None, "missing sensitivity policy")
    if mask is not None:
        require(type(mask) is int and 1 <= mask <= 30 and bits == 16, "invalid mixed precision mask")
        bits = 8 if mask & 1 else 4  # tied embedding/head row width
    if policy is not None:
        from allocate import validate as validate_layers
        require(bits==16 and mask is None, "conflicting policy")
        validate_layers(policy)
        if sensitivity:
            pairs = list(zip(policy[::2],policy[1::2]))
            require(all(p in ((6,6),(8,8),(18,20),(20,18)) for p in pairs)
                    and sum(p!=(6,6) for p in pairs) in (1,3), "invalid E32 moves")
        bits = 4  # tied table stays at Q4
    packers = {}
    if bits!=16:
        from block_quant import Packer
        packers = {b: Packer(b) for b in ((4,8) if mask is not None or policy is not None else (bits,))}
    length, = struct.unpack_from("<Q", data)
    require(0 < length <= min(1048576, len(data)-8), "invalid header length")
    base = length+8
    header = json.loads(data[8:base], object_pairs_hook=unique)
    validate(header, len(data)-base)

    def view(key):
        a, b = header[key]["data_offsets"]
        return memoryview(data)[base+a:base+b]

    embed = "model.embed_tokens.weight"
    require(hashlib.sha256(view(embed)).digest() == hashlib.sha256(view("lm_head.weight")).digest(),
            "tied head differs")
    digest = hashlib.sha256()
    offsets = {}
    tensors = {}
    shapes = schema()
    filename = "weights.bf16" if not packers else f"weights.q{bits}"
    if mask is not None:
        filename = "weights.mix"
    bindings = []
    if policy is not None:
        filename = "weights.sensitivity" if sensitivity else "weights.layers"
    tmp = dest / "weights.tmp"
    with tmp.open("wb") as out:
        def emit(key, local_mask=mask):
            raw = view(key)
            dims = shapes[key]
            precision = bits
            if len(dims)==2 and local_mask is not None:
                precision = 8 if local_mask & FAMILIES[key.split(".")[-2]] else 4
            packer = packers.get(precision)
            quant = packer is not None and len(dims)==2
            if quant:
                require(dims[1]%32==0, "partial row group")
            start = out.tell()
            chunk = 1<<20
            for offset in range(0,len(raw),chunk):
                block = raw[offset:offset+chunk]
                if quant:
                    block = packer.encode(block)
                digest.update(block)
                out.write(block)
            length = out.tell()-start
            expected = math.prod(dims)//32*packer.block_bytes if quant else len(raw)
            require(start%256==0 and length==expected, "bad tensor layout")
            tensors[key] = dict(offset=start,bytes=length,bits=precision if quant else 16,shape=dims)
        emit(embed)
        offsets["layers"] = out.tell()
        for i in range(N):
            start = out.tell()
            local_mask = policy[i] if policy is not None else mask
            row = {}
            for field, name, _ in LAYER:
                if field:
                    if policy is not None:
                        row[field] = out.tell()
                    else:
                        require(offsets.setdefault(field, out.tell()-start) == out.tell()-start, "bad layout")
                emit(f"model.layers.{i}.{name}.weight", local_mask)
            if policy is not None:
                bindings.append(row)
            else:
                require(offsets.setdefault("stride", out.tell()-start) == out.tell()-start, "bad stride")
        offsets["finalNorm"] = out.tell()
        emit("model.norm.weight")
        offsets["bytes"] = out.tell()
    require(all(n % 256 == 0 for n in offsets.values()), "unaligned binding")
    hexdigest = digest.hexdigest()
    h = ["#pragma once", "namespace compiled {",
         f"inline constexpr unsigned bits={bits};",
         f"inline constexpr size_t embedStride={offsets['layers']//V};",
         f'inline constexpr char weightFile[]="{filename}";']
    if mask is not None:
        h.insert(1, f"#define AIOS_MIXED_MASK {mask}")
    if policy is not None:
        require(offsets["bytes"]==460701696, "layer image size")
        if sensitivity:
            h.insert(1, "#define AIOS_SENSITIVITY 1")
        h.insert(1, "#define AIOS_LAYER_POLICY 1")
        fields = [field for field,_,_ in LAYER if field]
        h.append("struct Block { unsigned mask; size_t "+",".join(fields)+"; };")
        h.append("inline constexpr Block bank[28]={")
        for m,row in zip(policy,bindings):
            h.append("    {"+",".join(map(str,[m]+[row[f] for f in fields]))+"},")
        h.append("};")
    h.extend(f"inline constexpr size_t {k}={v};" for k, v in offsets.items())
    for k, v in (("sha", hexdigest), ("tokens", HASHES["tokenizer.json"]),
                 ("original", HASHES["model.safetensors"])):
        h.append(f'inline constexpr char {k}[]="{v}";')
    h.append("}")
    tmp.replace(dest / filename)
    (dest / "layout.h").write_text("\n".join(h)+"\n")
    if packers:
        manifest = dict(format="aios-group-v1",bits=bits,group=32,scale="F32LE",
                        source=HASHES["model.safetensors"],sha256=hexdigest,
                        alias={"lm_head.weight":embed},layout=offsets,tensors=tensors)
        label = f"E29 compiled bits={bits}"
        if mask is not None:
            manifest.update(format="aios-mixed-v1",bits="mixed",mask=mask)
            label = f"E30 compiled mask={mask}"
        if policy is not None:
            manifest.update(format="aios-layers-v1",bits="mixed",masks=policy,bindings=bindings)
            label = "E32 compiled" if sensitivity else "E31 compiled"
        blocks = sum(p.blocks for p in packers.values())
        energy = sum(p.energy for p in packers.values())
        relative = math.sqrt(sum(p.error for p in packers.values())/energy) if energy else 0.0
        (dest/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        print(f'{label} tensors={len(tensors)} blocks={blocks} '
              f'bytes={offsets["bytes"]} matrix_rel={relative:.9g} sha256={hexdigest}')
    else:
        print(f'E20 compiled tensors={len(header)-1} layers={N} bytes={offsets["bytes"]} '
              f'parameters={offsets["bytes"]//2} sha256={hexdigest}')

    return tensors

def main():
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--bits",type=int,choices=(4,8,16),default=16)
    options.add_argument("--mix", type=int, metavar="MASK", help="Q8 family mask (1..30), remaining matrices Q4")
    options.add_argument("--layers",type=Path,metavar="JSON",help="E31 fixed-size list of 28 layer masks")
    options.add_argument("--sensitivity",type=Path,metavar="JSON",help="E32 equal-size pair policy")
    args = parser.parse_args()
    policy = None
    if args.layers is not None or args.sensitivity is not None:
        from allocate import validate as validate_layers
        policy = json.loads((args.layers or args.sensitivity).read_text())
        validate_layers(policy)
    bits = args.bits
    dest = DEST if bits==16 else DEST.with_name(f"qwen-q{bits}")
    if args.mix is not None:
        if not 1 <= args.mix <= 30:
            parser.error("mixed precision mask must be in 1..30")
        dest = DEST.with_name("qwen-mixed")
    if policy is not None:
        dest = DEST.with_name("qwen-sensitivity" if args.sensitivity else "qwen-layers")
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        if name != "model.safetensors":
            require(hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == expected, name)
    with (SOURCE/"model.safetensors").open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        require(hashlib.sha256(data).hexdigest() == HASHES["model.safetensors"], "checkpoint hash mismatch")
        compile_image(data, dest, bits, args.mix, policy, args.sensitivity is not None)


if __name__ == "__main__":
    main()
