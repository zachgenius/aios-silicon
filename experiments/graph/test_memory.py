"""Memory-plan invariants, native read types and alias hazard tests."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from emit import build
from ir import Graph,check
from memory import layout,verify


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("accepted invalid plan")


def lifetimes():
    g=Graph()
    a=g.input("a",(128,),"float32")
    b=g.input("b",(128,),"float32")
    x=g.point("add",a,b)
    y=g.point("relu",x)
    z=g.point("mul",x.view((2,64)),a.view((2,64)))
    q=g.point("add",z,z)
    g.outputs.update(early=y,late=q,alias=b.view((4,32)))
    plan=layout(g,{})
    rows=plan["slots"]
    check(rows[x.slot]["last"]==2 and rows[b.slot]["last"]==4 and
          rows[y.slot]["last"]==4,"aliases and outputs")
    check(plan["mutable_bytes"]<plan["original_mutable_bytes"],"no reuse")
    for slot,key,n in [(x,"last",1),(q,"offset",rows[y.slot]["offset"]),
                       (y,"offset",rows[x.slot]["offset"]),(x,"offset",7),(a,"bytes",1)]:
        bad=deepcopy(plan)
        bad["slots"][slot.slot][key]=n
        reject(lambda:verify(g,bad,{}))
    g.calls.reverse()
    reject(lambda:layout(g,{}))
    print("PASS shared views, residual reads, early output, input alias, six invalid plans")


def randomized():
    rng=np.random.default_rng(90)
    better=0
    for _ in range(100):
        g=Graph()
        vals=[g.input("input",(64,),"float32")]
        for i in range(40):
            args=[vals[int(rng.integers(len(vals)))] for _ in range(2)]
            vals.append(g.emit("test",args,(int(rng.integers(1,1024)),),""))
        g.outputs.update(last=vals[-1],early=vals[6])
        p=layout(g,{})
        for i,r in enumerate(p["slots"]):
            for s in p["slots"][:i]:
                if r["last"]>=s["first"] and s["last"]>=r["first"]:
                    check(r["offset"]+r["bytes"]<=s["offset"] or
                          s["offset"]+s["bytes"]<=r["offset"],"random overlap")
        check(p["peak_live_bytes"]<=p["mutable_bytes"]<=layout(g,{},False)["mutable_bytes"],
              "random bounds")
        better+=p["policy"]=="largest_first"
    check(0<better<100,"missing policy coverage")
    print("PASS 100 random graphs, largest first won",better)


def native():
    import torch
    from safetensors.torch import save_file
    with TemporaryDirectory(dir="build/capture") as directory:
        root=Path(directory)
        x=np.linspace(-1,1,128,dtype=np.float32)
        bf=torch.tensor(x,dtype=torch.bfloat16)
        fp=torch.tensor(x[::-1].copy(),dtype=torch.float16)
        save_file({"k":bf,"v":fp},root/"mixed.safetensors")
        g=Graph()
        a=g.input("x",x.shape,"float32")
        b=g.constant(bf.float().numpy())
        c=g.constant(fp.float().numpy())
        d=g.constant(x.copy())
        early=g.point("add",a,b)
        late=g.point("add",g.point("mul",a,c),d)
        g.outputs.update(one=early,two=late,alias=a.view((2,64)),constant=g.constant(bf.float().numpy()))
        build(g,root/"image",root)
        rows=json.loads((root/"image/memory.json").read_bytes())["slots"]
        check([rows[i.slot]["storage"] for i in (b,c,d,g.outputs["constant"])]==
              ["bf16","fp16","float32","float32"],"source storage mismatch")
        for mode in ("cpu","gpu"):
            data=x.tobytes()+(-x).tobytes()+x.tobytes()
            got=subprocess.run([root/"image/run",mode],input=data,capture_output=True)
            if got.returncode:
                print(got.stderr.decode()[:2000])
            check(got.returncode==0,"native conversion")
            arr=np.frombuffer(got.stdout,dtype=np.float32).reshape(3,4,128)
            for i,v in enumerate((x,-x,x)):
                expect=[v+bf.float().numpy(),v*fp.float().numpy()+x,v,bf.float().numpy()]
                check(np.allclose(arr[i],expect,rtol=1e-6,atol=1e-7),"multi-output mismatch")
            check(np.array_equal(arr[0],arr[2]),"request contamination")
    print("PASS BF16 + FP16 + untouched FP32, returned constant, both native targets")


if __name__=="__main__":
    lifetimes()
    randomized()
    native()
