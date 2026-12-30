"""Offline lower bounds on storing the actual source history at 4K."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from long_verify import SOURCE,check,digest,load,prompt,record
import hashlib


def rounded(x,bits):
    # IEEE FP16, or a hypothetical fixed-width float retaining the FP32
    # exponent and the most significant fraction bits. Nearest, ties to even.
    if bits==16:
        return x.astype("<f2").astype("<f4")
    check(17<=bits<32,"storage width")
    shift=32-bits
    u=x.view("<u4")
    increment=np.uint32((1<<(shift-1))-1)+((u>>shift)&np.uint32(1))
    return (((u+increment)>>shift)<<shift).view("<f4")


@torch.no_grad()
def inspect(image):
    report=json.loads((image/"acceptance.json").read_text())
    check(all(digest(SOURCE/k)==sha for k,sha in report["source"].items()),"source drift")
    verified=report["verified"]
    tokens=prompt(verified["prompt"])
    check(hashlib.sha256(record(tokens,32)).hexdigest()==verified["request_sha256"],"fixture")
    torch.set_num_threads(6)
    model=load(SOURCE,"auto")
    n=len(tokens)
    seq=tokens+verified["ids"][:-1]
    out=model(input_ids=torch.tensor([seq]),use_cache=True,logits_to_keep=32)
    check(out.logits[0].argmax(1).tolist()==verified["ids"],"source drift")
    bank=[v[0].numpy() for layer in out.past_key_values.to_legacy_cache() for v in layer]
    check(all(np.isfinite(x).all() and x.dtype==np.float32 and x.shape[1]==len(seq) for x in bank),"source KV")
    w=(image/"data.bin").stat().st_size
    per=sum(x.shape[0]*x.shape[2] for x in bank)
    print("source positions",len(seq),"tensors",len(bank),"elements/position",per,"weight file",w)
    # Simple byte model, without actual DRAM counters. One sweep of each
    # weight and one read of each cache entry per feedback position.
    history=per*np.mean(np.arange(n+1,len(seq)+1))
    for bits in (16,20,21,22,24):
        errors=[]
        for x in bank:
            ref=x.astype("<f8")
            delta=rounded(x,bits)-ref
            denom=np.linalg.norm(ref)
            check(denom>0 and np.isfinite(delta).all(),"unrepresentable tensor")
            errors.append((float(np.abs(delta).max()),float(np.linalg.norm(delta)/denom)))
        peak,relative=np.max(errors,axis=0)
        print("width",bits,"nearest peak",float(peak),"max tensor relative",float(relative),
              "failed tensors",sum(r>=1e-4 for _,r in errors),"of",len(bank),
              "payload bytes",per*len(seq)*bits//8,"ideal byte reduction percent",
              round(100*(4-bits/8)*history/(w+4*history),3))
    print("PASS storage screen only, no kernel or end-to-end speed claim")


if __name__=="__main__":
    inspect(Path(sys.argv[1]))
