"""Check Q8_0 decoding independently of the model loader."""
from collections import Counter
from hashlib import sha256
import gguf
import numpy as np
import torch
from capture import load
from ir import check
from test_graph import CASES


def fingerprint(a):
    # GGUF converters can permute projection rows for rotary attention.
    # Compare multiplicity and every column of each row, allowing reordering.
    rows=np.ascontiguousarray(a,dtype="<f4").reshape(-1,a.shape[-1])
    digest=sha256()
    for key in sorted(sha256(row).digest() for row in rows):
        digest.update(key)
    return (a.shape,digest.hexdigest())


def verify():
    path,task=CASES["quantized"]
    torch.set_num_threads(2)
    model=load(path,task)
    imported=Counter(fingerprint(t.detach().numpy()) for t in model.state_dict().values())
    source=Counter()
    counts=Counter()
    for t in gguf.GGUFReader(str(path)).tensors:
        kind=t.tensor_type.name
        shape=tuple(map(int,t.shape[::-1]))
        if kind=="Q8_0":
            # One little-endian half scale and 32 signed bytes per block.
            raw=np.asarray(t.data).view(np.uint8).reshape(-1,34)
            scales=raw[:,:2].copy().view("<f2").astype(np.float32)
            a=(scales*raw[:,2:].view(np.int8)).reshape(shape)
        elif kind=="F32":
            a=t.data.reshape(shape)
        else:
            raise ValueError(kind)
        counts[kind]+=a.size
        source[fingerprint(a)]+=1
    print("source",source.total(),"loaded",imported.total(),"values",dict(counts))
    check(source==imported,"tensor shape or row values differ after import")
    print("PASS all GGUF row contents, permitting row permutations")


if __name__=="__main__":
    verify()
