"""E281. Dense prefill on the generic bounded replay runtime."""
import tempfile
from pathlib import Path
import subprocess

import numpy as np
import torch
from compiler import export
from ir import check
from test_batch import request,run
from test_dense import validate,verify_source,fingerprint
from test_replay import replies


def main():
    root=Path(tempfile.mkdtemp(dir="build/capture",prefix="cached-")).resolve()/"image"
    source=Path("models/qwen3")
    verify_source(source)
    _,model=export(source,{"input_ids":np.array([[1]],dtype=np.int64)},"auto",root,
                   context=64,prefill=32,opt="dense",archive=True)
    meta=validate(root)
    pre=meta["prefill"]
    check(pre["dense"] and not meta["dense"],"expected prompt-only tiles")
    hashes={"prefill"+str(j):v for j,v in enumerate(pre["archives"])}
    hashes.update(meta["controls"])
    for key,v in hashes.items():
        check(fingerprint((root/(key+".archive")).read_bytes())==v,"archive digest")
    print("image",root,"prefill",len(pre["archives"]),"controls",meta["controls"],
          "products",len(pre["dense"]),"state stride",pre["memory"]["state_stride"])
    rng=np.random.default_rng(281)
    tests=[(rng.integers(1,120000,n).tolist(),k) for n,k in
           [(32,5),(1,3),(31,3),(33,4),(49,3),(61,4),(64,1)]]
    tests.append(tests[0])
    payload=b"".join(request(p,k,i%2) for i,(p,k) in enumerate(tests))
    ref=replies(root,"batch",payload)
    replay=replies(root,"replay",payload)
    check(len(ref)==len(tests) and ref==replay and ref[0]==ref[-1],"replay isolation")
    data=run(root,"scores",payload)
    scores=np.frombuffer(data,"<f4").reshape(sum(k for p,k in tests),-1)
    print("requests",fingerprint(payload),"scores",fingerprint(data))
    cursor=0
    stops=[]
    expected=[]
    with torch.no_grad():
        for i,((p,k),(stop,ids)) in enumerate(zip(tests,ref,strict=True)):
            check(len(ids)==k and not stop,"length")
            # Causal teacher forcing gives an independent full-prefix reference for every step.
            gold=model(input_ids=torch.tensor([p+ids[:-1]]),use_cache=False).logits[0,-k:].numpy()
            got=scores[cursor:cursor+k]
            cursor+=k
            err=np.linalg.norm(got-gold,axis=1)/np.linalg.norm(gold,axis=1)
            print("case",len(p),k,"max relative L2",float(err.max()),"ids",ids)
            check(err.max()<1e-4 and list(gold.argmax(1))==ids==list(got.argmax(1)),"source logits")
            for j in (0,k//2,k-1):
                eos=ids[j]
                stops.append(request(p,k,(i+j)%2,eos))
                expected.append((1,ids[:ids.index(eos)+1]))
    check(replies(root,"replay",b"".join(stops))==expected,"EOS")
    for data,why in [(request([1]*64,2),b"bounds"),(request([1],0),b"bounds"),
                     (request([1],1,2),b"bounds"),(request([meta["outputs"][0]["shape"][-1]],1),b"range"),
                     (request([1],1)[:-1],b"incomplete prompt")]:
        p=subprocess.run([root/"run","replay"],input=data,capture_output=True,timeout=45)
        check(p.returncode==1 and why in p.stderr and not p.stdout,"guard")
    print("PASS",cursor,"score rows, one GPU submission per replay, two streams,",len(stops),"EOS cases and bounds")
    Path("build/capture/cached-replay").write_text(str(root)+"\n")


if __name__=="__main__":main()
