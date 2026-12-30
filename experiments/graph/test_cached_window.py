"""E283–284. State equivalence first, then matched autonomous latencies."""
from pathlib import Path
import json
import re
import subprocess
import sys
import numpy as np

from cached_window import BASE,runtime,folder,digest,check
from grouped import invoke,prompt,record,snapshot
from tiles import worker,bench,unpack
from gap_graph import command,fingerprint


def images():
    runtime(BASE)
    parent=folder("cached-window")
    control,dense=parent/"control",parent/"dense"
    plan=json.loads((dense/"manifest.json").read_text())["linked_dense"]
    check(digest((dense/"window").read_bytes())==plan["worker"],"host drift")
    for item in plan["matrices"]:
        check(digest((dense/("shape"+str(item["slot"])+".archive")).read_bytes())==item["archive"],"archive drift")
    return control,dense


def expected(n):
    full,left=divmod(n,256)
    if left>=32:return full+1
    while left:
        left-=5 if left==5 else min(4,left)
        full+=1
    return full


def inspect(root,cases,k,mode):
    cmd,env=worker(root,AIOS_CHECK_CACHE="1")
    p=subprocess.run([cmd[0],mode],input=b"".join(record(ids,k) for ids in cases),
                     capture_output=True,env=env,timeout=180)
    msg=p.stderr.decode()
    check(p.returncode==0 and "Apple M3 Max" in msg and "policy=native" in msg,msg[-512:])
    states=re.findall(r"active_kv (\d+) (\d+) ([0-9a-f]{64})",msg)
    cursors=[len(ids)+i for ids in cases for i in (0,k-1)]
    check([(int(n),int(b)) for n,b,h in states]==[(n,n*56*8*128*4) for n in cursors],"KV coverage")
    check(len(re.findall(r"GPU Apple M3 Max positions=",msg))==1,"worker reset")
    if mode=="scores":
        result=np.frombuffer(p.stdout,"<f4").reshape(len(cases),k,151936)
        check(np.isfinite(result).all(),"scores")
    else:
        result=[]
        submits=[]
        for ids,line in zip(cases,p.stdout.splitlines(),strict=True):
            out,v=unpack(line,ids,k)
            check(v[0]==expected(len(ids))+int(k>1),"decode submission")
            submits.append(int(v[0]))
            result.append(out)
        print(root.name,"submissions",submits)
    statehash=digest(json.dumps(states).encode())
    sizes=re.search(r"positions=(\d+) allocated=(\d+) cache=(\d+)",msg).groups()
    print(root.name,mode,"active KV records",len(states),"digest",statehash,"positions allocated cache",*sizes)
    return result,states


def gate():
    control,dense=images()
    rng=np.random.default_rng(283)
    lengths=[1025,1,5,15,16,17,31,32,33,63,64,65,127,128,129,255,256,257,287,288,289,511,512,513,1024]
    cases=[rng.integers(1,120000,n).tolist() for n in lengths]
    cases+=[cases[0],cases[7]]
    for requests,k in ((cases,4),([prompt(4096)],64)):
        print("verify lengths",list(map(len,requests)),k,digest(b"".join(record(p,k) for p in requests)))
        gold=invoke(BASE,requests,k)
        if len(requests)>1:
            check(gold[0].tobytes()==gold[-2].tobytes() and gold[7].tobytes()==gold[-1].tobytes(),"A/B/A")
        reference=None
        for root in (control,dense):
            scores,states=inspect(root,requests,k,"scores")
            ids,auto=inspect(root,requests,k,"generate")
            check(scores.tobytes()==gold.tobytes(),"full score mismatch "+root.name)
            check(ids==gold.argmax(2).tolist(),"feedback mismatch")
            check(states==auto,"score and autonomous KV")
            if reference is None:reference=states
            check(reference==states,"KV mismatch")
        print("PASS",gold.shape[0]*k,"rows",digest(gold.tobytes()),"IDs",digest(np.array(ids,"<u4").tobytes()))
    cmd,env=worker(dense)
    for n,k,token,why in ((0,1,0,"bounds"),(1,65,0,"bounds"),(32769,1,0,"bounds"),
                          (1,1,151936,"token range"),(2,1,1,"short prompt")):
        p=subprocess.run(cmd,input=np.array([n,k,token],"<u4").tobytes(),env=env,capture_output=True,timeout=15)
        check(p.returncode==1 and why.encode() in p.stderr and not p.stdout,"input guard")
    print("PASS active state, selected logits, GPU feedback, request isolation and five guards")


def timing():
    _,dense=images()
    snapshot()
    fingerprint()
    subprocess.run(["llama-cli","--version"],check=True)
    names={"selected":worker(BASE),"dense":worker(dense),"packed":worker(folder("operands-fixed")),
           "llama":command("default"),"llama32":command("auto32")}
    check(all("AIOS_CHECK_CACHE" not in env for _,env in names.values()),"diagnostics enabled")
    lengths=(4096,512,64)
    t=bench(names,[prompt(n) for n in lengths],32,iterations=6,pause=.15)
    for n in lengths:
        x=np.asarray(t[n,"dense"])[:,:3]
        for name in names:
            if name=="dense":continue
            y=np.asarray(t[n,name])[:,:3]
            print(n,name,"over dense first decode wall",*np.median(y/x,axis=0).round(4),
                  "dense wins",*(x<y).sum(axis=0),"of",len(x))
    print("PASS paired clients, stable histories and verified placement")


if __name__=="__main__":{"cached_check":gate,"cached_time":timing}[sys.argv[1]]()
