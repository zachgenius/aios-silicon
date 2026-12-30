"""Score and replay checks on linked graphs. No timing comparisons."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from compiler import import_graph
from emit import build
from indexed import lower,matrices
from ir import check
from optimize import fuse
from static_profile import profile
from step import prompt_graph
from test_batch import request,run
from test_graph import CASES,examples
from test_replay import check_requests
from test_step import record,oracle


def inspect(g,width):
    control=fuse(g)
    final=lower(control)
    stats=[]
    for label,graph in [("vector",control),("matrix",matrices(control)),("indexed",final)]:
        p=profile(graph,16,width)
        stats.append((p["dispatches"],p["logical_bytes"]))
        print(width,label,*stats[-1])
    print("indexed calls",p["calls"])
    check(all(a>c and b>d for (a,b),(c,d) in zip(stats,stats[1:])),"static regression")
    for op in ("indexed_matmul","scaled_softmax","indexed_point"):
        check(op in p["calls"],"pass not exercised "+op)
    return stats[0][0],stats[-1][0]


def scores(label,raw,refs):
    observed=np.frombuffer(raw,dtype="<f4").reshape(refs.shape)
    delta=observed-refs
    err=np.linalg.norm(delta,axis=1)/np.linalg.norm(refs,axis=1)
    print(label,len(err),"rows","max relative L2",float(err.max()),"max abs",float(np.abs(delta).max()))
    check(err.max()<1e-4 and np.array_equal(observed.argmax(1),refs.argmax(1)),label+" oracle")
    return observed


@torch.no_grad()
def verify(name):
    path,task=CASES[name]
    print("source",path)
    for row in Path(__file__).with_name("SHA256SUMS").read_text().splitlines():
        digest,file=row.split()
        if Path(file)==path or Path(file).parent==path:
            with open(file,"rb") as f:
                check(hashlib.file_digest(f,"sha256").hexdigest()==digest,"fixture "+file)
            print(digest,file)
    prompts=[e["input_ids"][0].tolist() for e in examples(name)]
    seed=np.array([[prompts[0][0]]],dtype="int64")
    g,model=import_graph(path,dict(input_ids=seed),task,16)
    pre=prompt_graph(model,dict(input_ids=torch.from_numpy(seed)),16,5)
    dec_counts=inspect(g,1)
    pre_counts=inspect(pre,5)
    cases=prompts+[prompts[0][:3],prompts[1]+[13,17]]
    refs=[oracle(model,p,16) for p in cases]
    answers=np.array([r for rows,p in zip(refs,cases) for r in rows[len(p)-1:]])
    payload=b"".join(request(p,17-len(p),i%2) for i,p in enumerate(cases))
    root=Path(tempfile.mkdtemp(prefix="indexed-"+name+"-",dir="build/capture"))/"image"
    print("deployment",root)
    with tempfile.TemporaryDirectory(dir=root.parent) as d:
        for i,opt in enumerate(("vector","indexed")):
            image=Path(d)/"control" if i==0 else root
            build(g,image,path,context=16,opt=opt,prompt=pre)
            meta=json.loads((image/"manifest.json").read_text())
            check(meta["dispatches"]==dec_counts[i] and meta["prefill"]["dispatches"]==pre_counts[i],
                  "generated dispatch drift")
            print(opt,"shared arena",meta["prefill"]["shared_arena_bytes"])
            rows=scores(opt,run(image,"scores",payload),answers)
            if i==0:
                control=rows
                digest=meta["weights_sha256"]
            else:
                check(digest==meta["weights_sha256"],"weight drift")
                scores("indexed vs vector",rows.tobytes(),control)
    libs=subprocess.check_output(["otool","-L",root/"run"],text=True)
    check(not any(s in libs.lower() for s in ("libtorch","libpython","onnxruntime","coreml","mlx.","accelerate.framework")),
          "runtime dependency")
    print("native libraries",[Path(s.split(" (")[0]).name for s in libs.splitlines()[1:]])
    order=[(j%2,j//2) for j in range(6)]
    inputs=b"".join(record(i,int(j==0),prompts[i][j]) for i,j in order)
    for mode in ("cpu","gpu"):
        scores(mode+" interleaved",run(root,mode,inputs),np.array([refs[i][j] for i,j in order]))
    check_requests(name,root)
    print("PASS",name,"indexed scores, control, interleaving and replay")


if __name__=="__main__":
    for name in ("quantized","decoder"):
        verify(name)
