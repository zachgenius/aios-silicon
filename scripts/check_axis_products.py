"""Compare symbolic acceptance with independent NumPy evaluations on unequal and equal axes."""
import ast
from collections import Counter
from itertools import permutations, product
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/"experiments"/p)
                for p in ("freestanding","graph")]
from operator_contracts import intrinsic


def fixture(expr):
    return f"""
def phase(obj, x, position_ids):
    p = position_ids[:,None,:].float()
    f = obj.inv_freq[None,:,None].float().expand(position_ids.shape[0],-1,1).to(x.device)
    ticks = {expr}
    angles = torch.cat((ticks,ticks),dim=-1)
    cos = angles.cos()*obj.attention_scaling
    sin = angles.sin()*obj.attention_scaling
    return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
"""


def outcome(batch, time, width, order, op, a, b, c):
    # All inputs are exactly representable. Distinct row/column values expose
    # bad permutations even when all three extents coincide.
    pos = np.arange(1,batch*time+1,dtype=np.float32).reshape(batch,time)
    freq = np.array([2,5,11,17,23][:width],dtype=np.float32)
    operands = dict(p=pos[:,None,:], f=np.broadcast_to(freq[None,:,None],(batch,width,1)))
    expected = pos[:,:,None]*freq
    left,right = operands[order[0]].transpose(a),operands[order[1]].transpose(b)
    try:
        result = op(left,right).transpose(c)
    except ValueError:
        return "incompatible"
    if result.shape!=expected.shape:
        return "wrong_shape"
    return "equivalent" if np.array_equal(result,expected) else "wrong_values"


def survey():
    axes = list(permutations(range(3)))
    counts = Counter()
    accepted = Counter()
    for order,(symbol,op),a,b,c in product(("pf","fp"),(("*",np.multiply),("@",np.matmul)),axes,axes,axes):
        expr = f"({order[0]}.permute{a} {symbol} {order[1]}.permute{b}).permute{c}"
        try:
            result = intrinsic("RotaryEmbedding",ast.parse(fixture(expr)).body[0])
        except ValueError:
            result = None
        distinct = outcome(2,3,5,order,op,a,b,c)
        equal = outcome(3,3,3,order,op,a,b,c)
        if (result=="rotary") != (distinct==equal=="equivalent"):
            raise ValueError(f"axis proof disagrees with independent controls for {expr} ({distinct}, {equal})")
        if result:
            accepted[op.__name__] += 1
        counts["distinct_"+distinct] += 1
        counts["equal_"+equal] += 1
    return dict(cases=sum(counts.values())//2,accepted=dict(accepted),outcomes=dict(counts))


if __name__=="__main__":
    print(json.dumps(survey(),sort_keys=True))
