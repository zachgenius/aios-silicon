"""E367. Audit incremental Metal state against full causal predictor prefixes."""
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np
import torch
from transformers import DynamicCache

from hybrid_build import compare,read,worker
from hybrid_original import original
from ir import check
from lens_mtp import load_head

BASE = Path("build/capture")


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    root = Path((BASE/"mtp-image").read_text().strip())
    panel = Path((BASE/"draft-panel").read_text().strip())
    raw = (panel/"panel.json").read_bytes()
    spec = json.loads((root/"resident.json").read_text())
    fields = json.loads((root/"paths.json").read_text())
    meta = json.loads(raw)
    frozen = (panel/"states.bin").read_bytes()
    check(sha256(frozen).hexdigest()==meta["states"],"E366 states")
    model = original()
    layer,rotary = load_head(model)
    peaks,records,total = {},[],0
    print("panel",sha256(raw).hexdigest())
    for i,c in enumerate(meta["cases"]):
        x,y = c["ids"],c["goal"]
        seq = x+y[:-1]
        inputs = torch.tensor([seq])
        full = model(input_ids=inputs,use_cache=False,output_hidden_states=True)
        check(full.logits.argmax(-1)[0,len(x)-1:].tolist()==y,"target")
        h = full.hidden_states[-1][:,:-1].contiguous()
        n = h.shape[1]
        check(n<64 and n==len(x)+31,"capacity")
        pos = torch.arange(n)[None,:]
        cache = DynamicCache(config=model.config)
        out = layer(hidden_states=h,token_embeddings=model.get_input_embeddings()(inputs[:,1:]),
                    position_ids=pos,position_embeddings=rotary(h,pos),cache=cache,
                    attention_mask=torch.full((n,n),-torch.inf).triu(1)[None,None])
        extent = 32*h.shape[-1]*4
        check(out[0,len(x)-1:].numpy().tobytes()==frozen[i*extent:(i+1)*extent],"E366 state drift")
        expected = []
        with worker(root/"resident","observe") as p:
            for j in range(n):
                vector = h[0,j].numpy().tobytes()
                p.stdin.write(struct.pack("<II",i%2,int(j==0))+vector+struct.pack("<q",seq[j+1]))
                p.stdin.flush()
                for v in spec["outputs"]:
                    a = read(p,v)
                    if not v["state"]:
                        b = out[:,j:j+1].numpy()
                        name = "hidden"
                        expected.append(a.tobytes())
                    else:
                        index,name,key = fields[v["name"].split("/")[1]]
                        if v["dtype"]=="int64":
                            b = np.array(j+1,dtype=np.int64)
                        else:
                            check(key is None and a.ndim==4 and not np.any(a[:,:,j+1:]),"unwritten cache")
                            a = a[:,:,:j+1]
                            b = getattr(cache.layers[index],name)[:,:,:j+1].numpy()
                    compare(a,b,name,peaks)
        check(len(expected)==n and max(peaks.values())<1e-4,"native state error "+str(peaks))
        records.append(h.numpy().tobytes()+b"".join(expected))
        total+=n
        print(c["name"],n,"peak relative L2",peaks)
    payload = b"".join(records)
    (root/"trajectories.bin").write_bytes(payload)
    (root/"inputs.json").write_text(json.dumps(dict(panel=sha256(raw).hexdigest(),
        vectors=sha256(payload).hexdigest(),total=total))+"\n")
    print("PASS",total,"incremental outputs, keys, values and counters",peaks,"bundle",sha256(payload).hexdigest())


if __name__=="__main__":
    main()
