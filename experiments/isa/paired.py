"""E139–141. Paired execution using the same arena, operands and reduction order."""
import hashlib
from pathlib import Path
import subprocess
import sys
import numpy as np
from backend import check,compile_graph,pack,verify_source
from compiler import import_graph
from ir import Graph
from projection import fixture,tree
from test_graph import examples,reference


def case(name):
    if name=="projection":
        x,w=fixture()
        g=Graph()
        a=g.input("x",(1,w.shape[1]),"float32")
        g.outputs["output"]=g.matmul(a,g.constant(w),linear=True)
        return g,[{"x":v[None]} for v in x],np.stack([tree(v,w) for v in x])
    check(name=="encoder","case")
    source=Path("models/graphs/text")
    for f in ("config.json","model.safetensors"):
        verify_source(source/f)
    samples=examples("encoder")
    print("input IDs",[s["input_ids"].tolist() for s in samples])
    g,model=import_graph(source,samples[0],"auto")
    refs=reference(model,source,samples)
    return g,samples,np.stack([np.concatenate([t.ravel() for t in tensors]) for tensors in refs])


def compare(name):
    g,samples,target=case(name)
    exe,count=compile_graph(g,direct=True)
    check(count=={"projection":1,"encoder":41}[name],"matrix coverage")
    a,b=[pack(g,s) for s in samples]
    x=a+b+a
    outputs=[]
    for args in ([],["--direct"]):
        p=subprocess.run([exe,*args],input=x,capture_output=True,cwd="/",timeout=120)
        msg=p.stderr.decode().strip()
        print(args or ["packed"],msg)
        check(p.returncode==0 and f"jobs=3 matrices={3*count} " in msg,"runtime")
        check(len(p.stdout)==target[0].nbytes*3,"output size")
        u,v,w=np.frombuffer(p.stdout,dtype="<f4").reshape(3,-1)
        check(u.tobytes()==w.tobytes() and not np.array_equal(u,v),"request isolation")
        y=np.stack([u,v])
        err=float(np.abs(y-target).max())
        print("values",y.size,"max_abs",err,"output sha256",hashlib.sha256(p.stdout).hexdigest())
        check(y.tobytes()==target.tobytes() if name=="projection" else err<1e-4,"reference")
        outputs.append(p.stdout)
    check(outputs[0]==outputs[1],"packed vs direct")
    if name=="encoder":
        bad=(1<<40).to_bytes(8,"little")+a[8:]
        p=subprocess.run([exe,"--direct"],input=bad,capture_output=True,timeout=30)
        check(p.returncode==1 and not p.stdout and b"index outside tensor" in p.stderr,"invalid ID")
        print("PASS invalid encoder input rejected")
    print("PASS",name,"direct vs CPU-packed exact bits, source check, A/B/A")
    return exe,count,a,b,outputs[0]


if __name__=="__main__":
    compare(sys.argv[1])
