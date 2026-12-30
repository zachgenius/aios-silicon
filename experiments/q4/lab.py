"""Paired, same-process Qwen4 measurements. Each line starts a fresh request."""
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import json
import os
import re
from collections import Counter
import subprocess
import sys
import time

from study import PROMPTS, ROOT, Text, check, environment, idle_required, load_snapshot, parse, request


def check_verifiers(log,modes,count):
    observed=Counter((int(w),int(v)) for w,v in
                     re.findall(r"df width=(\d+) cycles=.*? variant=(\d+)",log))
    masks={0:0,1:63,2:127}
    wanted=Counter(((m>>18)&15,masks[m>>22]) for m in modes if m>>18 for _ in range(count))
    check(observed==wanted,"wrong verifier or draft width")


def verify(modes,cases,env,binary=None):
    wire="".join(f"{mode} "+request(ids,n) for ids,n in cases for mode in modes)
    with TemporaryDirectory(dir=ROOT) as temp:
        file=Path(temp)/"scores"
        proc=subprocess.run([ROOT/(binary or ("flashlab" if "AIOS_Q4_FLASH" in env else "lab")),os.environ["Q4_MODEL"],file],input=wire,env=env,
                            text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        print(proc.stderr,end="",flush=True)
        proc.check_returncode()
        if "AIOS_Q4_FLASH" in env:
            check_verifiers(proc.stderr,modes,len(cases))
            if (5+(8<<18)) in modes and "AIOS_DF_CHECK" in env:
                check("CPU five-layer draft reference" in proc.stderr,"CPU reference missing")
        lines=iter(proc.stdout.splitlines())
        total=0
        digest=sha256()
        with file.open("rb") as f:
            for ids,n in cases:
                for mode in modes:
                    out=parse(next(lines))[2]
                    check(0<len(out)<=n and (len(out)==n or out[-1] in (248044,248046)),"cap")
                    size=len(out)*248320*4
                    data=f.read(size)
                    check(len(data)==size,"logits size")
                    if mode==modes[0]:
                        expected=(out,data)
                        total+=len(out)
                        digest.update(data)
                    if data!=expected[1]:
                        first=next(i for i,(a,b) in enumerate(zip(data,expected[1])) if a!=b)
                        print("first different decision",first//(248320*4),"ID equality",out==expected[0])
                    check(out==expected[0] and data==expected[1],f"logit mismatch {mode} {len(ids)}")
                print("verified",len(ids),n,out[:6],out[-2:])
            check(not f.read(1) and next(lines,None) is None,"excess")
        print("exact logits",modes,total,digest.hexdigest())


def compare(modes,cases,env,rounds,binary=None):
    idle_required()
    rows=[]
    expected={}
    load_snapshot()
    with subprocess.Popen([ROOT/(binary or ("flashlab" if "AIOS_Q4_FLASH" in env else "lab")),os.environ["Q4_MODEL"]],env=env,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p:
        for t in range(-1,rounds):
            for j in range(len(cases)):
                i=(j+max(t,0))%len(cases)
                ids,n=cases[i]
                lead=(i+max(t,0))%len(modes)
                for mode in modes[lead:]+modes[:lead]:
                    idle_required()
                    wire=f"{mode} "+request(ids,n)
                    begin=time.monotonic()
                    p.stdin.write(wire)
                    p.stdin.flush()
                    reply=p.stdout.readline()
                    wall=1000*(time.monotonic()-begin)
                    first,decode,out=parse(reply)
                    idle_required()
                    check(len(out)==n and first>0 and decode>0 and wall+.01>=first+decode,"time or length")
                    check(expected.setdefault(i,out)==out,"decision drift")
                    if t<0:
                        continue
                    r=dict(mode=mode,prompt=i,trial=t,first=first,decode=decode,wall=wall,ids=out)
                    rows.append(r)
                    print("sample",json.dumps(r),flush=True)
            load_snapshot()
        p.stdin.close()
        check(p.wait()==0,"runner exit")
    summarize(rows,modes,len(cases),rounds)
    return rows


def summarize(rows,modes,count,rounds):
    keys={(i,t) for i in range(count) for t in range(rounds)}
    check(len(rows)==len(keys)*len(modes),"sample size")
    for mode in modes:
        group={(r["prompt"],r["trial"]):r for r in rows if r["mode"]==mode}
        check(set(group)==keys,"coverage")
        if mode==modes[0]:
            control=group
        check(all(group[k]["ids"]==control[k]["ids"] for k in keys),"ids")
        print("mode",mode,"median first/decode_tps/client_tps",
              round(median(x["first"] for x in group.values()),3),
              round(median(1000*(len(x["ids"])-1)/x["decode"] for x in group.values()),3),
              round(median(1000*len(x["ids"])/x["wall"] for x in group.values()),3))
        if mode!=modes[0]:
            for metric in ("first","decode","wall"):
                ratios=[control[k][metric]/group[k][metric] for k in keys]
                print(metric,"median paired ratio",round(median(ratios),4),"wins",
                      sum(v>1 for v in ratios),"of",len(keys))


def main():
    stage=sys.argv[1]
    tok=Text()
    ids=[tok.encode(s) for s in PROMPTS]
    long=tok.encode("The quick brown fox jumps over the lazy dog. "*14)
    controls=[(x,5) for x in ids]+[(long[:n],2) for n in (1,4,16,17,32)]
    controls+=[(long[:127],1),(long[:15]+[248044,17,12],3),(ids[0],5)]
    bench=[(x,8) for x in ids]
    env=environment("batch")
    if stage=="curve-generation":
        env.update(AIOS_Q4_FLASH="8")
        modes=[5,5+(2<<18)+(1<<22),5+(8<<18)+(1<<22),5+(8<<18)+(2<<22)]
        prompts=["The tallest mountain in Japan is",
                 "Write a function in Python that reverses a list in place.",
                 "The lighthouse keeper opened the door and discovered"]
        print("fresh prompts",prompts,"modes",modes)
        cases=[(tok.encode(s),20) for s in prompts]
        verify(modes,cases+[(long[:119],9),(ids[0],1),cases[0]],env,"curvelab")
        rows=compare(modes,cases,env,4,"curvelab")
        print("paired verifier change at width eight")
        summarize([r for r in rows if r["mode"] in modes[-2:]],modes[-2:],len(cases),4)
    elif stage in ("verify-fast","df-compare"):
        env.update(AIOS_Q4_FLASH="4")
        pairs=[[5+(w<<18),5+(w<<18)+(1<<22)] for w in (2,4,8)]
        print("prompts",PROMPTS)
        if stage=="verify-fast":
            modes=[5]+sum(pairs,[])
            verify(modes,[(x,9) for x in ids]+[(long[:119],9),(long[:127],1),
                   (long[:15]+[248044,17,12],6),(ids[0],9)],env)
        else:
            for old,new in pairs:
                print("cohort",old>>18,flush=True)
                compare([5,old,new],[(x,12) for x in ids],env,3)
    elif stage=="df-holdout":
        env.update(AIOS_Q4_FLASH="auto")
        modes=[5]+[5+(w<<18)+(1<<22) for w in (2,4,9)]
        prompts=["The largest planet in our solar system is",
                 "Write a Python function to compute the sum of a list of integers.",
                 "On a cold autumn evening, a small fox wandered into a garden and"]
        print("holdout",prompts,flush=True)
        cases=[(tok.encode(s),12) for s in prompts]
        verify(modes,cases,env)
        compare(modes,cases,env,4)
    elif stage=="adaptive":
        env.update(AIOS_Q4_FLASH="auto")
        modes=[5,5+(2<<18),5+(9<<18)]
        fresh=["The first three prime numbers are", "A short Python program to count the vowels in a word is",
               "In a distant city, an old clockmaker found a small wooden box containing"]
        print("holdout",fresh)
        cases=[(tok.encode(s),12) for s in fresh]
        verify(modes,cases+[(long[:119],9),(ids[0],1),cases[0]],env)
        compare(modes,cases,env,3)
    elif stage=="flash-debug":
        env.update(AIOS_Q4_FLASH="8",AIOS_DF_CHECK="1")
        verify([5,5+(8<<18)],[(ids[0],9)],env)
    elif stage=="flash-check":
        env.update(AIOS_Q4_FLASH="4",AIOS_DF_CHECK="1")
        print("exhaustive top16 and cold draft cache checks enabled")
        modes=[5]+[5+(w<<18) for w in (2,4,8)]
        verify(modes,[(ids[0],10),(long[:15]+[248044,17,12],6),(ids[0],4)],env)
    elif stage=="flash-pairs":
        env.update(AIOS_Q4_FLASH="4")
        modes=[5]+[5+(w<<18) for w in (2,4,8)]
        compare(modes,[(x,12) for x in ids],env,4)
    elif stage=="journal-mini":
        env.update(AIOS_Q4_MTP="1",AIOS_Q4_LAB_JOURNAL="1")
        verify([5,198677],[(ids[0],10)],env)
    elif stage=="journal":
        env.update(AIOS_Q4_MTP="1",AIOS_Q4_LAB_JOURNAL="1")
        base=21+65536+8*256
        modes=[5,base,base+131072]+[base+131072+m*4096 for m in (1,4,7)]
        verify(modes,[(ids[0],17),(long[:17],10),(long[:15]+[248044,17,12],12)],env)
        # One verified prefix followed by a miss, with and without a full state copy.
        modes=[base+4096*3,base+4096*3+131072]
        compare(modes,[(x,13) for x in ids],env,2)
    elif stage=="fusion-check":
        modes=[5,197]
        ids=[tok.encode(s) for s in ("Ice melts at","Three short words that rhyme with light are",
                    "An array contains twelve integers. To find the largest absolute difference between any two of its elements,")]
        verify(modes,[(x,6) for x in ids],env)
        compare(modes,[(x,10) for x in ids],env,4)
    elif stage=="width":
        env["AIOS_Q4_MTP"]="1"
        print("Teacher-forced proposals for verification cost only. No draft time.")
        modes=[5,21+8*256]+[21+65536+256*n for n in (2,4,8)]
        cases=[(x,17) for x in ids]
        verify(modes,cases+[(long[:17],9)],env)
        compare(modes,cases,env,3)
    elif stage=="routed":
        modes=[5,69,133,197]
        verify(modes,controls,env)
        compare(modes,bench,env,4)
    elif stage=="replay":
        env=environment("gpu4",True)
        env["AIOS_Q4_ICB"]="1"
        env["AIOS_Q4_TEST"]="1"
        modes=[5,37]
        cases=[(x,16) for x in ids]
        verify(modes,controls+[(long[:64],64),(ids[1],10),(ids[0],5)],env)
        compare(modes,cases,env,4)
    elif stage=="neural":
        env["AIOS_Q4_MTP"]="1"
        modes=[5,13,21]
        cases=[(x,16) for x in ids]
        verify(modes,cases+[(long[:17],6),(long[:64],64),(ids[0],4)],env)
        compare(modes,cases,env,3)
    elif stage=="kernel-holdout":
        modes=[0,5,7]
        unseen=["A compass points toward","What is the sum of seventeen and twenty three?",
                "A programmer has to read a file and count the number of times each word appears in that file. The first step is to"]
        cases=[(tok.encode(s),12) for s in unseen]
        print("fresh cases",cases)
        verify(modes,cases,env)
        compare(modes,cases,env,3)
    elif stage=="kernels":
        modes=[0,1,2,4,7]
        verify(modes,controls,env)
        compare(modes,bench,env,5)
    else:
        raise ValueError(stage)


if __name__=="__main__":
    main()
