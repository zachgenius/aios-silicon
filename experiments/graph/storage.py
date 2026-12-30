"""Preserve source encodings only when decoding reproduces captured FP32 bits."""
from collections import defaultdict
from hashlib import sha256
import numpy as np
from ir import check


def unpack(raw,fmt):
    if fmt=="bf16":
        return (raw.view("<u2").astype("<u4")<<16).view("<f4")
    if fmt=="fp16":
        return raw.view("<f2").astype("<f4")
    check(fmt=="q8_0","unknown storage")
    blocks=raw.view(np.uint8).reshape(-1,34)
    scales=blocks[:,:2].copy().view("<f2").astype("<f4")
    return (blocks[:,2:].view(np.int8)*scales).reshape(-1)


def match_half(constants,source,bindings=None):
    import torch
    from safetensors import safe_open
    by_shape=defaultdict(list)
    for slot,a in constants.items():
        by_shape[a.shape].append(slot)
    index={}
    for file in sorted(source.glob("*.safetensors")):
        with safe_open(file,framework="pt",device="cpu") as tensors:
            for key in tensors.keys():
                desc=tensors.get_slice(key)
                fmt={"BF16":"bf16","F16":"fp16"}.get(desc.get_dtype())
                shape=tuple(desc.get_shape())
                if not fmt or shape not in by_shape:
                    continue
                if shape not in index:
                    table=defaultdict(list)
                    for slot in by_shape[shape]:
                        table[sha256(np.ascontiguousarray(constants[slot])).digest()].append(slot)
                    index[shape]=table
                raw=tensors.get_tensor(key).reshape(-1).view(torch.uint16).numpy()
                digest=sha256()
                for i in range(0,raw.size,1<<20):
                    digest.update(unpack(raw[i:i+(1<<20)],fmt))
                for slot in index[shape].pop(digest.digest(),[]):
                    if bindings is not None:
                        bindings[slot]=(file.name,key)
                    yield slot,fmt,raw


def match_blocks(constants,source):
    import gguf
    # Match rows by content, including repeated rows. Some importers permute
    # the rows of a projection. Neither names nor model-specific rules enter.
    groups=defaultdict(list)
    for slot,a in constants.items():
        if a.ndim==2 and a.shape[-1]%32==0:
            groups[a.shape].append(slot)
    indices={}
    for tensor in gguf.GGUFReader(str(source)).tensors:
        shape=tuple(map(int,tensor.shape[::-1]))
        if tensor.tensor_type.name!="Q8_0" or shape not in groups:
            continue
        if shape not in indices:
            table=defaultdict(list)
            for slot in groups[shape]:
                keys=[sha256(np.ascontiguousarray(row)).digest() for row in constants[slot]]
                table[sha256(b"".join(sorted(keys))).digest()].append((slot,keys))
            indices[shape]=table
        raw=tensor.data.view(np.uint8).reshape(shape[0],-1)
        rows=[sha256(unpack(row,"q8_0")).digest() for row in raw]
        matches=indices[shape].pop(sha256(b"".join(sorted(rows))).digest(),[])
        for slot,keys in matches:
            positions=defaultdict(list)
            for j,key in enumerate(rows):
                positions[key].append(j)
            order=[positions[key].pop() for key in keys]
            yield slot,"q8_0",raw[order].reshape(-1)


def preserve(g,source,*,bindings=None):
    if source is None:
        return {}
    returned={x.slot for x in g.outputs.values()}
    constants={k:a for k,a in g.constants.items() if k not in returned and a.dtype==np.float32}
    if source.is_dir():
        candidates=match_half(constants,source,bindings)
    elif source.suffix.lower()==".gguf":
        candidates=match_blocks(constants,source)
    else:
        return {}
    result={}
    for k,fmt,raw in candidates:
        # Check the final row order bitwise, including signed zeros. Keep
        # temporary conversion buffers bounded even for large embeddings.
        expected=np.ascontiguousarray(constants[k]).reshape(-1).view("<u4")
        step=34*32768 if fmt=="q8_0" else 1<<20
        pos=0
        for j in range(0,raw.size,step):
            decoded=unpack(raw[j:j+step],fmt).view("<u4")
            check(np.array_equal(decoded,expected[pos:pos+decoded.size]),"storage conversion changed value")
            pos+=decoded.size
        check(pos==expected.size and k not in result,"weight extent or duplicate")
        result[k]=(fmt,raw)
    return result
