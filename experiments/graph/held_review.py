"""Validate and report E393 runs using only a saved trace and the standard library."""
from itertools import permutations
from math import isfinite
from pathlib import Path
from statistics import median
import json
import sys

ENGINES=("base","queue","llama")
PROMPTS=("physics","memo","recipe","algebra","java","japanese","spanish","logic")
LENGTHS=(11,8,10,15,19,9,10,21)
PINS=dict(base="0551306bbeb7e346f9ea316ccc0a9c9c6375a0e4df33ee907fcf7311a977ca92",
          queue="538054319edc50601350fc931a05342c4c46ae57aac4cc671ae47e4fb1296997",
          llama="3ddff0cb12e359d8a1f2dc60fe78539de233c7ef775295e6ad05105a928b1971")


def check(ok,message):
    if not ok:raise ValueError(message)


def times(v):
    check(len(v)==3 and all(isfinite(t) and t>0 for t in v),"invalid duration")


def state(s):
    check(s["gpu"] is None or 0<=s["gpu"]<=100,"GPU utilization")
    check(all(isfinite(s[k]) and s[k]>=0 for k in ("pressure","swapouts","free_pages","load")),
          "system sample")


def validate(rows):
    check(rows and rows[0]["test"] in ("stream","pause"),"unknown panel")
    test=rows[0]["test"]
    orders=list(permutations(ENGINES))
    indices=(0,5,3,1,4,2) if test=="stream" else (0,5,3,1,4,2,4,2)
    expected=[(r,e) for r,i in enumerate(indices) for e in orders[i]]
    check([(x["round"],x["engine"]) for x in rows]==expected,"engine order or coverage")
    for x in rows:
        r=x["round"]
        check(x["test"]==test,"panel mismatch")
        state(x["before"])
        state(x["after"])
        if test=="stream":
            first=[(r+i)%8 for i in range(8)]
            if r%2:first.reverse()
            check(x["order"]==first+first[4:]+first[:4] and len(x["times"])==16,
                  "stream order or count")
            for t in x["times"]:times(t)
            check(isfinite(x["wall"]) and x["wall"]>=sum(v[0] for v in x["times"]),
                  "stream wall")
        else:
            check(x["prompt"]==r and [w["delay"] for w in x["windows"]]==
                  ([30,5] if r%2 else [5,30]),"pause order or prompt")
            for w in x["windows"]:
                times(w["setup"])
                times(w["times"])
                state(w["state"])
                check(isfinite(w["elapsed"]) and w["elapsed"]>=1000*w["delay"]-.1,
                      "early arrival")
    return test


def load(path):
    lines=Path(path).read_text().splitlines()
    check("Clean working tree" in lines and lines[-1]=="Suite exit=0","trace header")
    check([s for s in lines if s.startswith("held ")]==
          [f"held {i} {p} {LENGTHS[i]} 33" for i,p in enumerate(PROMPTS)],"held cases")
    rows=[json.loads(s.removeprefix("measurement ")) for s in lines if s.startswith("measurement ")]
    test=validate(rows)
    check(f"PASS {test} held panel, exact IDs and request counts" in lines,"live checks")
    # Tie each row to its own launch, executable, placement and warmup count.
    start=0
    for x in rows:
        end=next(i for i in range(start,len(lines)) if lines[i].startswith("measurement "))
        block=lines[start:end]
        e=x["engine"]
        mode="llama" if e=="llama" else "base"
        n,k=(17,529) if test=="stream" else (5,69)
        check(f"starting {test} {x['round']} {e}" in block and
              f"worker 0 {mode} {PINS[e]}" in block and
              f"checked 0 {mode} requests {n} IDs {k}" in block,"worker identity or counts")
        check([s for s in block if s.startswith("residency ")]==
              (["residency queue allocations 6 bytes 1627078656"] if e=="queue" else []),
              "queue policy")
        if e=="llama":
            for marker in ("offloaded 25/25","Apple M3 Max","K=f16 V=f16","Flash Attention enabled"):
                check(any(marker in s for s in block),"llama.cpp placement")
        start=end+1
    return rows


def summary(v):
    return " ".join(f"{t:.4f}" for t in (median(v),min(v),max(v)))


def compare(label,groups):
    print(label,"ms median min max")
    for e in ENGINES:print(e,summary(groups[e]))
    for a,b in (("queue","base"),("queue","llama"),("base","llama")):
        pairs=list(zip(groups[a],groups[b],strict=True))
        d=[x-y for x,y in pairs]
        p=[100*(x/y-1) for x,y in pairs]
        print(a+"/"+b,"paired ms",summary(d),"paired %",summary(p),
              "wins",sum(x<0 for x in d),"of",len(pairs))


def review(rows):
    test=validate(rows)
    print(test,"launches",len(rows))
    samples=[x[k] for x in rows for k in ("before","after")]
    if test=="stream":
        for engine in ENGINES:
            group=[x for x in rows if x["engine"]==engine]
            print(engine,"block ms",*[round(x["wall"],3) for x in group])
            print(engine,"outputs/s",summary([528000/x["wall"] for x in group]))
            print(engine,"first/last 8 mean ms per request",
                  *[summary([sum(t[0] for t in x["times"][i:i+8])/8 for x in group])
                    for i in (0,8)])
        compare("16 consecutive requests",{e:[x["wall"] for x in rows if x["engine"]==e]
                                           for e in ENGINES})
    else:
        by_delay={}
        for delay in (5,30):
            windows=[(x["engine"],w) for x in rows for w in x["windows"] if w["delay"]==delay]
            states=[w["state"] for _,w in windows]
            samples.extend(states)
            print("delay",delay,"overshoot ms",summary([w["elapsed"]-delay*1000 for _,w in windows]))
            print("pre-request GPU %",*[s["gpu"] for s in states])
            by_delay[delay]={e:[w["times"][0] for k,w in windows if k==e] for e in ENGINES}
            for engine in ("base","queue"):
                v=[w["times"] for e,w in windows if engine==e]
                print(engine,"GPU ms",summary([t[2] for t in v]),"wall minus GPU ms",
                      summary([t[0]-t[2] for t in v]))
            for i,name in enumerate(PROMPTS):
                print(name,*(round(by_delay[delay][e][i],3) for e in ENGINES))
            compare(f"after {delay} s",by_delay[delay])
        for e in ENGINES:
            print(e,"paired 30s minus 5s ms",
                  summary([a-b for a,b in zip(by_delay[30][e],by_delay[5][e],strict=True)]))
    print("pressure levels",sorted(set(s["pressure"] for s in samples)),
          "swapout change",samples[2*len(rows)-1]["swapouts"]-samples[0]["swapouts"],
          "load",summary([s["load"] for s in samples]))


if __name__=="__main__":
    check(len(sys.argv)>1,"supply trace paths")
    for path in sys.argv[1:]:review(load(path))
