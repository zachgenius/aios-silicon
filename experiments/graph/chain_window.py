"""E285–286. Join the last staged prefill tile to the autonomous decode."""
from contextlib import ExitStack
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
import numpy as np

from cached_window import EXTRA,compile_host,folder,digest,check
from test_cached_window import images,expected
from grouped import prompt,record,snapshot
from tiles import worker,read


def launch(root,mode,**options):
    if mode=="stage":
        return worker(root,"legacy",AIOS_PREFILL_GROUP="16",**options)
    cmd,env=worker(root,**options)
    if mode=="chain":cmd[1]="chain"
    return cmd,env


def parse(line,n,k,mode):
    length,count,num,a,b,c,d,*tokens=line.split()
    check((int(length),int(count),len(tokens))==(n,k,k),"response length")
    full,left=divmod(n,256)
    groups=(full+(1 if left>=32 else left)+15)//16
    wanted=expected(n) if mode=="generate" else groups
    if mode!="chain" and k>1:wanted+=1
    check(int(num)==wanted,"submission count")
    check((float(a)==0 and float(c)==0)==(mode=="chain"),"phase visibility")
    check(float(b)>0 and float(d)>0,"timing")
    return tuple(map(int,tokens)),int(num),float(b),float(d)


def verify(root,mode,cases):
    cmd,env=launch(root,mode,AIOS_CHECK_CACHE="1")
    p=subprocess.run(cmd,env=env,input=b"".join(record(x,k) for x,k in cases),
                     capture_output=True,timeout=180)
    msg=p.stderr.decode()
    check(p.returncode==0 and msg.count("GPU Apple M3 Max positions=")==1 and "policy=native" in msg,msg[-700:])
    states=re.findall(r"active_kv (\d+) (\d+) ([0-9a-f]{64})",msg)
    if mode!="chain":
        check(len(states)==2*len(cases),"state coverage")
        states=states[1::2]
    ids=[]
    submits=[]
    for (x,k),line,(n,size,h) in zip(cases,p.stdout.splitlines(),states,strict=True):
        check(int(n)==len(x)+k-1 and int(size)==int(n)*56*8*128*4,"end state")
        seq,count,_,_=parse(line,len(x),k,mode)
        ids.append(seq)
        submits.append(count)
    print(root.name,mode,"submits",submits,"IDs and terminal KV",digest(json.dumps([ids,states]).encode()))
    return ids,states


def gate():
    _,dense=images()
    parent=Path(tempfile.mkdtemp(dir="build/isa",prefix="chain-")).resolve()
    rng=np.random.default_rng(285)
    cases=[(prompt(4096),32)]
    cases+=[(rng.integers(0,151936,n).tolist(),k) for n,k in
            [(1,1),(17,3),(31,3),(32,1),(33,64),(64,8),(129,5),(256,4),(257,7),(511,5),(513,4)]]
    cases.extend([cases[2],cases[4]])
    print("cases",[(len(x),k) for x,k in cases],digest(b"".join(record(x,k) for x,k in cases)))
    gold=verify(dense,"generate",cases)
    for name,base in (("dense",dense),("packed",folder("operands-fixed"))):
        root=parent/name
        root.mkdir()
        for f in base.iterdir():
            if f.suffix in (".inc",".metallib",".archive") or f.name=="data.bin":
                (root/f.name).hardlink_to(f)
        compile_host(root,EXTRA+["-DAIOS_OPERANDS","-DAIOS_FIXED_SHAPES"])
        meta=json.loads((dense/"manifest.json").read_text())
        meta.pop("linked_dense")
        meta["chained"]=dict(layout=name,worker=digest((root/"window").read_bytes()))
        (root/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
        for mode in ("generate","stage","chain"):
            check(verify(root,mode,cases)==gold,"history or terminal KV mismatch")
    Path("build/isa/chained-window").write_text(str(parent)+"\n")
    print("PASS histories and terminal states",sum(k for _,k in cases),"IDs per variant")


def timing():
    parent=folder("chained-window")
    rng=random.Random(286)
    names=["generate","stage","chain"]
    snapshot()
    for name in ("packed","dense"):
        root=parent/name
        stamp=json.loads((root/"manifest.json").read_text())["chained"]
        check(stamp==dict(layout=name,worker=digest((root/"window").read_bytes())),"worker drift")
        print(name,stamp)
        with ExitStack() as stack:
            procs={}
            logs={}
            for mode in names:
                cmd,env=launch(root,mode)
                check("AIOS_CHECK_CACHE" not in env,"diagnostic timing")
                logs[mode]=stack.enter_context(tempfile.TemporaryFile())
                procs[mode]=stack.enter_context(subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE,stderr=logs[mode]))
            for n in (4096,512):
                k=32
                data=record(prompt(n),k)
                print("fixture",n,k,digest(data))
                order=names.copy()
                times={m:[] for m in names}
                gold=None
                for i in range(-1,6):
                    if i%2==0:rng.shuffle(order)
                    else:order.reverse()
                    for m in order:
                        time.sleep(.15)
                        start=time.monotonic()
                        line=read(procs[m],data)
                        wall=(time.monotonic()-start)*1000
                        ids,num,total,gpu=parse(line,n,k,m)
                        if gold is None:gold=ids
                        check(gold==ids,"unstable generation")
                        print(name,n,i,m,num,round(wall,3),total,gpu)
                        if i>=0:times[m].append([wall,total,gpu])
                print("history",digest(np.array(gold,"<u4").tobytes()))
                for m in names:
                    t=np.asarray(times[m])
                    print("median wall worker GPU",name,n,m,*np.median(t,axis=0).round(3))
                    if m!="chain":
                        y=np.asarray(times["chain"])
                        print("chain over",m,*np.median(y/t,axis=0).round(4),"chain wins",*(y<t).sum(axis=0))
            for m,p in procs.items():
                p.stdin.close()
                check(p.wait(timeout=15)==0,"worker failure")
                logs[m].seek(0)
                log=logs[m].read()
                check(b"GPU Apple M3 Max" in log and b"policy=native" in log and b"active_kv" not in log,"placement")
    print("PASS autonomous timing and submission counts")


if __name__=="__main__":{"cached_chain":gate,"chain_time":timing}[sys.argv[1]]()
