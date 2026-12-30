"""Warm paired Qwen4 runs. Paths and inputs are fixed across modes."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from bench import PROMPTS, load_snapshot
from check import ROOT, Text, check, parse, request
from load_guard import idle_required


def command(mode):
    folder={"original":"ref","e59":"e59"}.get(mode)
    cwd=ROOT/folder if folder else Path(".")
    path=((cwd if folder else ROOT)/"target").resolve()
    if mode in ("df8","dfauto"):
        path=(ROOT/"flash").resolve()
    return [path,os.environ["Q4_MODEL"]], cwd


def environment(mode, profile=False):
    env={k:v for k,v in os.environ.items() if not k.startswith("AIOS_Q4_")}
    if mode.startswith("gpu"):
        env["AIOS_Q4_GROUP"]=mode[3:]
    if mode in ("df8","dfauto"):
        env["AIOS_Q4_FLASH"]=mode[2:]
    if mode=="mtp":
        env["AIOS_Q4_MTP"]="1"
    if mode=="replay":
        env.update(AIOS_Q4_GROUP="4",AIOS_Q4_ICB="1")
    if mode=="draft":
        env["AIOS_Q4_DRAFT"]="1"
    if profile:
        env["AIOS_Q4_PROFILE"]="1"
    return env


def verify(modes,ids):
    cases=[(x,4) for x in ids[:3]]
    cases += [(ids[3][:n],2) for n in (1,16,17,32)]
    cases += [(ids[3][:15]+[248044,17,12],3),(ids[3][:127],1),cases[0]]
    if "df8" in modes:
        cases+=[(ids[3][:64],64),(ids[1],10),cases[0]]
    if "gpu4" in modes or "draft" in modes:
        cases+=[(ids[3][:64],64),(ids[1],9),cases[0]]
    if "draft" in modes:
        cases+=[(ids[3][:32],32),(ids[1],32),(ids[0],32),cases[0]]
    wire="".join(request(x,n) for x,n in cases)
    previous=None
    print("cases (prompt,cap)", [(len(x),n) for x,n in cases],flush=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        for mode in modes:
            cmd,cwd=command(mode)
            path=(Path(tmp)/mode).resolve()
            env=environment(mode)
            if mode.startswith("gpu"):
                env["AIOS_Q4_TEST"]="1"
                env["AIOS_Q4_PROFILE"]="1"
            proc=subprocess.run(cmd+[path],input=wire,cwd=cwd,text=True,env=env,
                                stdout=subprocess.PIPE,check=True)
            rows=[parse(s)[2] for s in proc.stdout.splitlines()]
            check(len(rows)==len(cases) and rows[0]==rows[-1],"isolation or count")
            check(all(0<len(r)<=n and (len(r)==n or r[-1] in (248044,248046))
                      for r,(_,n) in zip(rows,cases)),"stop")
            logits=path.read_bytes()
            count=sum(map(len,rows))
            check(len(logits)==count*248320*4,"logit shape")
            print(mode,count,"decisions",sha256(logits).hexdigest(),rows,flush=True)
            if previous is not None:
                check(previous[0]==rows,"greedy mismatch")
                if previous[1]!=logits:
                    for i in range(count):
                        sl=slice(i*248320*4,(i+1)*248320*4)
                        if previous[1][sl]!=logits[sl]:
                            raise ValueError(f"logit mismatch at decision {i}")
            else:
                previous=rows,logits
    print("All captured logits identical")


def group(mode, cases, rounds, profile=False):
    idle_required()
    load_snapshot()
    cmd,cwd=command(mode)
    rows=[]
    print("begin",mode,flush=True)
    with subprocess.Popen(cmd,cwd=cwd,text=True,env=environment(mode,profile),
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        for trial in range(-1,rounds):
            for j in range(len(cases)):
                idle_required()
                i=(j+max(trial,0))%len(cases)
                ids,limit=cases[i]
                line=request(ids,limit)
                t=time.monotonic()
                p.stdin.write(line)
                p.stdin.flush()
                reply=p.stdout.readline()
                wall=1000*(time.monotonic()-t)
                first,decode,out=parse(reply)
                idle_required()
                check(len(out)==limit and first>0 and wall>0,"length or time")
                if trial>=0:
                    r=dict(prompt=i,n=len(ids),trial=trial,mode=mode,first=first,decode=decode,
                           wall=wall,out=out)
                    rows.append(r)
                    print("trial",json.dumps(r),flush=True)
        p.stdin.close()
        check(p.wait()==0,"engine")
    return rows


def compare(modes,cases,rounds):
    print("cases",cases)
    rows=[]
    answers={}
    for order in (modes,modes[::-1]):
        for mode in order:
            block=group(mode,cases,rounds)
            for r in block:
                check(answers.setdefault(r["prompt"],r["out"])==r["out"],"text divergence")
            rows+=block
            print("order",order[0],mode,"median first ms",
                  [median(r["first"] for r in block if r["prompt"]==i) for i in range(len(cases))])
    load_snapshot()
    for mode in modes:
        for i,(ids,limit) in enumerate(cases):
            a=[r for r in rows if r["prompt"]==i and r["mode"]==mode]
            print("summary",mode,len(ids),"tokens",limit,"first_ms",round(median(r["first"] for r in a),3),
                  "wall_ms",round(median(r["wall"] for r in a),3),
                  "client_tps",round(median(1000*limit/r["wall"] for r in a),2),
                  "decode_tps",round(median(1000*(limit-1)/r["decode"] for r in a),2) if limit>1 else "-")
    print("PASS",len(rows),"matched trials")


def main():
    tok=Text()
    ids=[tok.encode(s) for s in PROMPTS]
    ids.append(tok.encode("The quick brown fox jumps over the lazy dog. "*14))
    modes=["original","batch"]
    stage=sys.argv[1]
    if stage=="flash-release":
        verify(["batch","df8","dfauto"],ids)
    elif stage=="release-check":
        verify(["e59","batch","gpu4","mtp","replay"],ids)
    elif stage=="draft-check":
        verify(["batch","draft"],ids)
    elif stage=="draft":
        compare(["batch","draft"],[(x,32) for x in ids[:3]]+[(ids[3][:32],32)],3)
    elif stage=="gpu-check":
        verify(["batch","gpu1","gpu4"],ids)
    elif stage=="gpu-groups":
        compare(["batch","gpu1","gpu4"],[(x,16) for x in ids[:3]],3)
    elif stage=="prefill-check":
        verify(modes,ids)
    elif stage=="prefill":
        compare(modes,[(x,1) for x in ids[:3]]+[(ids[3][:n],1) for n in (16,32)],3)
    elif stage=="profile":
        group("batch",[(ids[2],6),(ids[3][:32],3)],1,True)
    else:
        raise ValueError(stage)


if __name__=="__main__":
    main()
