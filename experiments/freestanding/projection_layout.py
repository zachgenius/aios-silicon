"""Select complete, privately consumed BF16 matrices for compile-time packing."""
from collections import Counter
from ir import check


def schedule(graph,packed):
    """Tune only single-consumer, full BF16 matrices. Avoid tied embeddings."""
    uses=Counter(v.slot for _,args,_,_ in graph.calls for v in args)
    uses.update(v.slot for v in graph.outputs.values())
    chosen={}
    for op,args,_,_ in graph.calls[:-1]:
        if op!="linear" or len(args)!=2:
            continue
        v=args[1]
        if (v.slot not in packed or uses[v.slot]!=1 or len(v.shape)!=2 or
                packed[v.slot][0]!="bf16" or packed[v.slot][1].shape!=(v.count,)):
            continue
        n,k=v.shape
        # E723 streamed panels. Wide outputs with moderate depth or
        # medium outputs at depth 2048 benefit from contiguous stripes.
        # For other large matrices use lookahead in the original layout.
        if n>=256 and k>=1024 and n%16==0 and k%64==0:
            striped=(n>=3072 and k<=2048) or (k==2048 and 1024<=n<=2048)
            chosen[v.slot]=(striped,2 if striped and n<=2048 else 1)
    return chosen


def write_stripes(f,raw,n,k):
    """Emit groups of four rows in depth steps of 16, with bounded workspace."""
    import numpy as np
    check(raw.dtype==np.dtype("<u2") and raw.shape==(n*k,) and n%4==k%16==0,"stripe shape")
    groups=raw.reshape(n//4,4,k//16,16)
    step=max(1,(1<<20)//(8*k))
    for start in range(0,len(groups),step):
        part=groups[start:start+step]
        np.ascontiguousarray(part.transpose(0,2,1,3)).tofile(f)
