"""Distinguish variation in the source computation from native cache error."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from long_verify import SOURCE,compare,digest,execute,load,prompt,record,check


@torch.no_grad()
def inspect(root):
    report=json.loads((root/"acceptance.json").read_text())
    check(all(digest(root/name)==sha for name,sha in report["files"].items()),"image drift")
    check(all(digest(SOURCE/name)==sha for name,sha in report["source"].items()),"source drift")
    b=json.loads((root/"manifest.json").read_text())["binding"]
    sample=report["verified"]
    tokens=prompt(sample["prompt"])
    wire=record(tokens,sample["outputs"])
    check(hashlib.sha256(wire).hexdigest()==sample["request_sha256"],"fixture")
    state=execute(root,"state",wire)
    logits=execute(root,"scores",wire)
    check(hashlib.sha256(state).hexdigest()==sample["cache_sha256"] and
          hashlib.sha256(logits).hexdigest()==sample["score_sha256"],"replay drift")
    generated=sample["ids"]
    seq=tokens+generated[:-1]
    native=np.frombuffer(state,"<f4").reshape(b["states"],b["kv"],len(seq),b["dim"])
    scores=np.frombuffer(logits,"<f4").reshape(len(generated),-1)
    torch.set_num_threads(6)
    model=load(SOURCE,"auto")
    full=model(input_ids=torch.tensor([seq]),use_cache=True,logits_to_keep=len(generated))
    past=None
    last=[]
    for j in range(0,len(tokens),b["tile"]):
        out=model(input_ids=torch.tensor([tokens[j:j+b["tile"]]]),use_cache=True,past_key_values=past,logits_to_keep=1)
        past=out.past_key_values
    last.append(out.logits[0,0].numpy())
    for token in generated[:-1]:
        out=model(input_ids=torch.tensor([[token]]),use_cache=True,past_key_values=past,logits_to_keep=1)
        past=out.past_key_values
        last.append(out.logits[0,0].numpy())

    def bank(cache):
        values=[None]*b["states"]
        for slots,layer in zip(b["links"],cache.to_legacy_cache(),strict=True):
            for index,v in zip(slots,layer,strict=True):
                values[index]=v[0].numpy()
        return values

    a=bank(full.past_key_values)
    c=bank(past)
    truth=full.logits[0].numpy()
    incremental=np.stack(last)
    for name,left,right,s,t in [("source chunk vs full",c,a,incremental,truth),
                                  ("native vs full",native,a,scores,truth),
                                  ("native vs chunk",native,c,scores,incremental)]:
        metrics=[compare(x,y) for x,y in zip(left,right,strict=True)]
        peak=max(range(len(metrics)),key=lambda i:metrics[i][0])
        diff=np.abs(left[peak]-right[peak])
        idx=tuple(map(int,np.unravel_index(diff.argmax(),diff.shape)))
        old=max(np.max(np.abs(x[:,:len(tokens)]-y[:,:len(tokens)])) for x,y in zip(left,right,strict=True))
        greedy=sum(s.argmax(1)==t.argmax(1))
        print(name,"score metrics",compare(s,t),"greedy",greedy,"/",len(t),
              "KV metrics",np.max(metrics,axis=0).tolist(),"prompt max",float(old),
              "peak tensor",peak,"head position lane",idx,"values",float(left[peak][idx]),float(right[peak][idx]),
              "exceeding 1e-4",sum(np.count_nonzero(np.abs(x-y)>1e-4) for x,y in zip(left,right,strict=True)))
    print("PASS deterministic deployment and two source schedules, review discrepancies")


if __name__=="__main__":
    inspect(Path(sys.argv[1]))
