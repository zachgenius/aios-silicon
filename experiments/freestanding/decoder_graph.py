"""Trusted, fixed-capacity decoder graph. No emitted code or checkpoint paths."""
from base64 import b64decode, b64encode
from hashlib import sha256
from typing import NamedTuple
import json

import numpy as np

from survey import capture, sources
from ir import Graph, check
from memory import lifetimes
from state import transition
from storage import preserve

LIMIT = 16 << 20
ATTRS = {"axis", "axes", "epsilon", "start", "step"}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def envelope(graph):
    return canonical(dict(graph=graph, sha256=sha256(canonical(graph)).hexdigest())) + b"\n"


def describe(g, origin, capacity, bindings):
    def view(v):
        return [v.slot, v.shape]

    constants = []
    size = 0
    for k, a in g.constants.items():
        if k in bindings:
            ref = dict(tensor=bindings[k])
        else:
            size += a.nbytes
            check(size <= LIMIT // 2, "too much inline data for reusable graph")
            ref = dict(literal=b64encode(a.tobytes()).decode("ascii"))
        constants.append([k, ref])
    # A compact mask encodes a circular state transition. Older readers must
    # reject this graph even if the caller reuses the same checkpoint.
    rows = g.inputs["mask"].shape[-1]
    mixed = any(v.shape[2]!=rows for v in list(g.inputs.values())[3:])
    version = 3 if mixed else 2 if rows < capacity else 1
    return dict(version=4 if "memory_0" in g.inputs else version, source=origin, capacity=capacity,
                values=[[v.shape, v.dtype] for v in g.values],
                inputs=[[n, v.slot] for n, v in g.inputs.items()],
                outputs=[[n, view(v)] for n, v in g.outputs.items()],
                constants=constants,
                calls=[[op, [view(v) for v in args], y.slot,
                        {k: val for k, val in g.attrs.get(y.slot, {}).items() if k in ATTRS}]
                       for op, args, y, _ in g.calls])


def check_extended(source, graph):
    if graph["capacity"] > 2048:
        limit = json.loads((source/"config.json").read_text()).get("max_position_embeddings")
        check(graph["version"] == 1 and type(limit) is int and graph["capacity"] <= limit,
              "graph capacity mismatch: extended context requires full attention within checkpoint bounds")


def freeze(source, output, capacity, definition=None):
    check(2 <= capacity <= 8192, "guest capacity")
    check(not output.exists(), "output already exists")
    origin = sources(source)
    check(any(k.endswith(".safetensors") for k in origin), "original checkpoint required")
    if definition is None:
        check(capacity<=512,"extended context requires static capture")
        g, model = capture(source, capacity)
        del model
        transition(g, capacity, window=True)
        lifetimes(g)
        bindings = {}
        preserve(g, source, bindings=bindings)
    else:
        from source_reader import Reader, Decoder
        with definition.open("rb") as f:
            data = f.read(LIMIT+1)
        check(len(data) <= LIMIT, "source too large")
        print("definition sha256", sha256(data).hexdigest())
        try:
            g, bindings = Reader(data, Decoder(source, origin, capacity)).read()
        except (IndexError, KeyError, StopIteration, AttributeError, ArithmeticError,
                RecursionError, SyntaxError, TypeError) as e:
            raise ValueError(f"unsupported model definition or checkpoint: {e}") from e
    graph = describe(g, origin, capacity, bindings)
    check_extended(source, graph)
    data = envelope(graph)
    check(len(data) <= LIMIT, "graph file too large")
    check(sources(source) == origin, "source changed during capture")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(data)
    print("graph bytes", len(data), "calls", len(g.calls), "references", len(bindings),
          "literals", len(g.constants)-len(bindings))


class Segments:
    """Emit checked matrix spans in expert-major order, one map at a time."""
    def __init__(self):
        self.nbytes=0
        self.spans=[]

    def append(self,raw):
        self.spans.append((raw.filename,raw.offset,raw.dtype,raw.size))
        self.nbytes+=raw.nbytes

    def tofile(self,out):
        for path,start,dtype,n in self.spans:
            np.memmap(path,mode="r",offset=start,dtype=dtype,shape=(n,)).tofile(out)


class BoundTensor(NamedTuple):
    """Storage already matched bit for bit by preserve() during capture."""
    fmt: str
    raw: np.memmap | Segments


def expert_keys(prefix,role,count,marker="expert_stack"):
    # Legacy split SwiGLU convention. w1 is gate, w3 is up, w2 is down.
    check(type(prefix) is str and role in ("gate_up","down") and 1<=count<=256,"expert stack")
    check(marker in ("expert_stack","expert_projections"),"expert layout")
    gate,up,down=(("w1","w3","w2") if marker=="expert_stack"
                  else ("gate_proj","up_proj","down_proj"))
    return [f"{prefix}.{i}.{key}.weight" for i in range(count)
            for key in ((gate,up) if role=="gate_up" else (down,))]


def tensor(source, origin, headers, ref, value):
    if len(ref)==4:
        from ir import Value
        marker,prefix,role,shards=ref
        check(len(value.shape)==3 and isinstance(shards,(list,tuple)),
              "expert stack reference")
        count,n,h=value.shape
        keys=expert_keys(prefix,role,count,marker)
        check(len(shards)==len(keys) and (role=="down" or n%2==0),"expert stack extent")
        matrix=Value(value.slot,(n//2 if role=="gate_up" else n,h),value.dtype)
        spans=Segments()
        fmt=None
        for shard,key in zip(shards,keys,strict=True):
            part=tensor(source,origin,headers,(shard,key),matrix)
            check(fmt in (None,part.fmt),"mixed expert encodings")
            fmt=part.fmt
            spans.append(part.raw)
        return BoundTensor(fmt,spans)
    name, key = ref
    check(name in origin and name.endswith(".safetensors") and key != "__metadata__",
          "unknown tensor shard")
    path = source / name
    if name not in headers:
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            check(0 < length <= LIMIT, "tensor header size")
            headers[name] = (8+length, json.loads(f.read(length)))
    base, table = headers[name]
    check(type(key) is str and key in table, "missing tensor key")
    row = table[key]
    fmt = {"BF16": "bf16", "F16": "fp16", "F32": "float32"}.get(row["dtype"])
    dtype = np.dtype("<f4" if fmt=="float32" else "<u2")
    lo, hi = row["data_offsets"]
    check(fmt and value.dtype == "float32" and row["shape"] == list(value.shape)
          and type(lo) is type(hi) is int and 0 <= lo < hi <= path.stat().st_size-base
          and hi-lo == value.count*dtype.itemsize, "invalid tensor binding")
    raw = np.memmap(path, mode="r", offset=base+lo, dtype=dtype, shape=(value.count,))
    return BoundTensor(fmt, raw)


def thaw(path, source, origin, expected=None):
    with path.open("rb") as f:
        data = f.read(LIMIT+1)
    check(len(data) <= LIMIT, "graph file too large")
    doc = json.loads(data)
    d = doc["graph"]
    check(set(doc) == {"graph", "sha256"} and doc["sha256"] == sha256(canonical(d)).hexdigest(), "graph checksum")
    check(set(d) == {"version","source","capacity","values","inputs","outputs","constants","calls"}
          and type(d["version"]) is int and d["version"] in (1,2,3,4), "graph schema")
    check(d["source"] == origin, "graph checkpoint mismatch")
    capacity = d["capacity"]
    check(type(capacity) is int and 2 <= capacity <= 8192 and expected in (None, capacity),
          "graph capacity mismatch")
    check_extended(source, d)
    check(len(d["calls"]) <= 8192 and len(d["values"]) <= 32768, "graph limits")
    g = Graph()

    def shape(dims):
        check(isinstance(dims, list) and all(type(x) is int for x in dims), "invalid shape")
        return dims

    def slot(i):
        check(type(i) is int and 0 <= i < len(g.values), "graph slot")
        return g.values[i]

    def view(pair):
        i, dims = pair
        return slot(i).view(shape(dims))

    for dims, dtype in d["values"]:
        g.value(shape(dims), dtype)
    for name, i in d["inputs"]:
        check(isinstance(name, str) and name not in g.inputs, "duplicate input")
        g.inputs[name] = slot(i)
    check(len(set(g.inputs.values())) == len(g.inputs), "aliased inputs")
    for name, pair in d["outputs"]:
        check(isinstance(name, str) and name not in g.outputs, "duplicate output")
        g.outputs[name] = view(pair)
    for op, args, i, attrs in d["calls"]:
        y = slot(i)
        check(isinstance(op, str) and 1 <= len(args) <= 4 and isinstance(attrs, dict)
              and attrs.keys() <= ATTRS, "graph operation")
        for k, v in attrs.items():
            if k == "axes":
                attrs[k] = tuple(shape(v))
            else:
                check(type(v) is (float if k == "epsilon" else int), "graph attribute")
        g.calls.append((op, tuple(map(view, args)), y, None))
        if attrs:
            g.attrs[i] = attrs
    headers = {}
    inline = 0
    for i, ref in d["constants"]:
        v = slot(i)
        check(i not in g.constants, "duplicate constant")
        if set(ref) == {"tensor"}:
            g.constants[i] = tensor(source, origin, headers, ref["tensor"], v)
        else:
            check(set(ref) == {"literal"}, "unknown constant")
            inline += v.size
            check(inline <= LIMIT // 2, "too much inline data for reusable graph")
            raw = b64decode(ref["literal"], validate=True)
            check(len(raw) == v.size, "literal extent")
            g.constants[i] = np.frombuffer(raw, dtype=v.dtype).reshape(v.shape)
    lifetimes(g)
    rows = capacity
    check(("memory_0" in g.inputs)==(d["version"]==4), "recurrent graph version")
    if d["version"]==4:
        from source_ops import config_for
        cfg=config_for(source,capacity)
        n=cfg["num_hidden_layers"]
        kinds=["conv_history","selective_state"] if "time_step_rank" in cfg else ["diagonal_state"]
        writers={v.slot:op for op,_,v,_ in g.calls}
        check(cfg["layer_types"]==["recurrent"]*n and
              [writers.get(v.slot) for v in list(g.outputs.values())[1:]]==kinds*n,"recurrent layers")
    schedule = None
    if d["version"] in (2,3):
        from source_ops import config_for,cache_rows
        schedule = cache_rows(config_for(source,capacity),capacity)
        rows = max(schedule)
        check(min(schedule)<capacity and (d["version"]==3)==(min(schedule)<rows),
              "circular graph requires a smaller window")
    transition(g, rows, window=True, layer_rows=schedule)
    return g, capacity
