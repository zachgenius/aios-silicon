"""E403. Check cross-engine trajectories and independent branch replay before timing."""
from contextlib import contextmanager
from pathlib import Path
import json
import math
import os
import struct
import subprocess
import sys
from time import perf_counter_ns

sys.path.insert(0,str(Path(__file__).resolve().parent))
from depth_check import inputs,pins
from fork_client import ROOT,OFF,ask as fork,check
from match35_check import EXE,BASE,MODEL,digest,cases,ask,report_log
from match35_convert import SOURCE
from peer_schedule import SINGLE,GROUP

HERE=Path(__file__).resolve().parent
MLX=Path("/opt/homebrew/opt/mlx-lm/libexec/bin/python")
FORK=BASE/"peer_fork"
PANEL=BASE/"peer.json"
INDEX=(0,1,2,3,7,8,9,10)


def build():
    print(subprocess.check_output(["llama-cli","--version"],stderr=subprocess.STDOUT,text=True)[-300:])
    cmd=["xcrun","clang++","-std=c++20","-O3","-Wno-deprecated-declarations"]
    for lib in ("llama.cpp","ggml"):
        p=Path("/opt/homebrew/opt")/lib
        cmd+=["-I"+str(p/"include"),"-L"+str(p/"lib")]
    for name,exe in (("match35",EXE),("peer_fork",FORK)):
        subprocess.run([*cmd,HERE/(name+".cpp"),"-lllama","-lggml","-lggml-base","-o",exe],
                       check=True,timeout=90)
    print(subprocess.check_output(["otool","-L",FORK],text=True))


def identities():
    files=[EXE,FORK,ROOT/"generate",ROOT/"depth_generate",ROOT/"depth_verified.json",
           ROOT/"data.bin",MODEL,HERE/"peer_mlx.py",SOURCE/"config.json",
           SOURCE/"model.safetensors-00001-of-00001.safetensors",
           Path("/opt/homebrew/opt/llama.cpp/lib/libllama.dylib"),MLX]
    result={p.name:digest(p) for p in files}
    print("identities",result)
    check(result[MODEL.name]=="fa49d3e10c862b249af8daed62cf22e5772b1e4f8ccd0dfeaaf70051563254b8","conversion")
    return result


@contextmanager
def worker(key,width=0,*,binary=None):
    if key=="aios":
        cmd=[ROOT/("depth_generate" if width else "generate")]
    elif key=="mlx":
        check(not width,"MLX single only")
        cmd=[MLX,"-B",HERE/"peer_mlx.py",SOURCE.absolute()]
    else:
        cmd=[(binary or FORK).absolute() if width else EXE.absolute(),MODEL.absolute(),key]
        if width:
            cmd.append(str(width))
    log=BASE/f"peer-{key}-{width}.log"
    with log.open("wb") as stream,subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=stream,cwd="/",env=dict(os.environ,HF_HUB_OFFLINE="1")) as p:
        try:
            yield p
        finally:
            p.stdin.close()
            rc=p.wait(timeout=90)
            if rc:
                print(key,"exit",rc,log.read_text()[-1200:])
            check(rc==0,"worker "+key)
            report_log(log,key in ("default","f32","spare","backend","inspect"))
            if key=="mlx":
                check("gpu" in log.read_text() and "bfloat16" in log.read_text(),"MLX placement or precision")


def single(p,key,row):
    name="compact" if key=="aios" else key
    return ask({name:p},name,row)


def grouped(p,key,row):
    ids,b,k=row
    if key=="aios":
        values,t,_=fork(p,ids,b,k)
        return [list(x) for x in values],t
    buf=struct.pack(f"<4I{len(ids)}I",len(ids),b,k,OFF,*ids)
    start=perf_counter_ns()
    p.stdin.write(buf)
    p.stdin.flush()
    line=p.stdout.readline()
    wall=(perf_counter_ns()-start)/1e6
    a=line.split()
    check(len(a)==4+b*(3+k) and int(a[0])==k+1 and int(a[1])==b,"llama decode count")
    t=[wall,float(a[2]),float(a[3])]
    check(all(math.isfinite(x) and x>0 for x in t),"timing")
    values=[]
    for i in range(4,len(a),k+3):
        root,score=int(a[i]),float(a[i+1])
        suffix=list(map(int,a[i+3:i+3+k]))
        check(int(a[i+2])==k and math.isfinite(score) and
              all(0<=x<248320 for x in [root,*suffix]),"branch result")
        values.append([root,score,suffix])
    check(len({v[0] for v in values})==b and values==sorted(values,key=lambda v:(-v[1],v[0])),"rank")
    return values,t


def main():
    build()
    ids=identities()
    rows=[r for group in cases().values() for r in group]
    data=inputs()
    branches=[data[i] for i in INDEX]
    ref=json.loads((ROOT/"depth_verified.json").read_text())
    check(ref["pins"]==pins(),"E400 drift")
    g={}
    for key in GROUP:
        g[key]=[None]*len(branches)
        for width in (4,8):
            with worker(key,width) as p:
                for j,row in enumerate(branches):
                    if row[1]==width:
                        v,_=grouped(p,key,row)
                        g[key][j]=v
                        if key=="aios":
                            check(v==ref["reference"][INDEX[j]],"E400 mismatch")
        exact=common=ordered=0
        for j,results in enumerate(g[key]):
            gold={r:s for r,_,s in g["aios"][j]}
            ordered+=int(list(gold)==[r for r,_,s in results])
            common+=sum(r in gold for r,_,s in results)
            exact+=sum(gold.get(r)==s for r,_,s in results)
        print("fork",key,"ordered sets",ordered,"/8 common roots",common,"exact suffix",exact,"/48")
        with worker(key) as p:
            replay=0
            for j,results in enumerate(g[key]):
                for r,_,s in results:
                    got,_=single(p,key,("forced",branches[j][0]+[r],s))
                    if got!=s:
                        print("replay mismatch",key,j,r,s,got)
                    replay+=int(got==s)
            print("independent replay",key,replay,"/48")
            check(replay==48,"independent replay")
    outputs={}
    for key in SINGLE:
        with worker(key) as p:
            out=[single(p,key,row)[0] for row in rows]
        outputs[key]=out
        lengths=[next((i for i,(a,b) in enumerate(zip(row[2],o,strict=True)) if a!=b),len(o))
                 for row,o in zip(rows,out,strict=True)]
        exact=[row[2]==o for row,o in zip(rows,out,strict=True)]
        print("single",key,"prefixes",lengths,"exact",sum(exact),"/18 held",sum(exact[10:]),"/8")
        check(key!="aios" or all(exact),"AIOS drift")
    PANEL.write_text(json.dumps(dict(ids=ids,rows=rows,branches=branches,group=g,single=outputs))+"\n")
    print("PASS panel",digest(PANEL))


if __name__=="__main__":
    main()
