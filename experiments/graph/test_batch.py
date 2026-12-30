"""Exercise linked prefill and decode against uncached source execution."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from statistics import median

import numpy as np
from compiler import export
from ir import check
from test_graph import CASES,examples
from test_step import oracle
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"q4"))
from load_guard import idle_required

ROOT=Path("build/capture/perf")


def request(ids,limit=12,stream=0,eos=0xffffffff):
    return struct.pack("<"+"I"*(4+len(ids)),stream,len(ids),limit,eos,*ids)


def run(image,mode,payload):
    p=subprocess.run([image/"run",mode],input=payload,capture_output=True,timeout=240)
    if p.returncode:
        print(p.stderr.decode()[:2500])
        raise ValueError(mode)
    return p.stdout


def verify(name):
    idle_required()
    path,task=CASES[name]
    prompts=[e["input_ids"][0].tolist() for e in examples(name)]
    root=Path(tempfile.mkdtemp(prefix="linked-",dir=ROOT))/"image"
    print("deployment",root)
    _,model=export(path,dict(input_ids=np.array([[prompts[0][0]]],dtype=np.int64)),
                   task,root,context=16,opt="vector",prefill=5)
    meta=json.loads((root/"manifest.json").read_text())
    print("prefill",meta["prefill"]["dispatches"],"shared arena",meta["prefill"]["shared_arena_bytes"])
    cases=prompts+[prompts[0][:3],prompts[1]+[13,17]]
    refs=[]
    for p in cases:
        rows=oracle(model,p,16)
        refs.extend(rows[len(p)-1:])
    refs=np.array(refs)
    raw=run(root,"scores",b"".join(request(p,17-len(p),i%2) for i,p in enumerate(cases)))
    observed=np.frombuffer(raw,dtype="<f4").reshape(refs.shape)
    err=np.linalg.norm(refs-observed,axis=1)/np.linalg.norm(refs,axis=1)
    print(name,len(err),"rows","max relative L2",float(err.max()),"max abs",float(np.abs(refs-observed).max()))
    check(err.max()<1e-4 and np.array_equal(observed.argmax(1),refs.argmax(1)),"uncached oracle")
    ids=refs.argmax(1)[:24].reshape(2,12)
    idle_required()
    replies=run(root,"batch",b"".join(request(prompts[i%2],stream=i%2) for i in range(8))).splitlines()
    check(len(replies)==8,"response count")
    rows=[]
    for i,line in enumerate(replies):
        x=line.split()
        check(x[:3]==[b"12",b"0",b"12"] and list(map(int,x[6:]))==ids[i%2].tolist(),"generated output")
        if i>=2:
            print("batch",line.decode())
            rows.append(list(map(float,x[3:6])))
    print("median first",median(x[0] for x in rows),"total",median(x[1] for x in rows),
          "decode",median(11000/(x[1]-x[0]) for x in rows))
    idle_required()
    (ROOT/(name+".linked")).write_text(str(root)+"\n")
    print("PASS",name,"linked prompt, exact greedy IDs, alternating streams, lengths 3, 5 and 7")


if __name__=="__main__":
    verify(sys.argv[1] if len(sys.argv)>1 else "decoder")
