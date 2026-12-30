"""Review the recorded long runs without GPU activity."""
import ast
import json
from pathlib import Path
import re
from statistics import median
from ir import check


def read(stage):
    path=Path("results")/f"2026-12-23-graph-window-{stage}.txt"
    s=path.read_text()
    check("Clean working tree" in s and s.endswith("Suite exit=0\n"),stage)
    return s.splitlines()


def main():
    native=read("perf")
    controls=read("control")
    recall=read("recall")
    rows=[json.loads(x[7:]) for x in native if x.startswith("sample ")]
    check(len(rows)==10,"trial count")
    for n,count in ((4096,4),(32768,1)):
        mask=[r for r in rows if r["n"]==n]
        want=mask[0]["ids"]
        check(len(want)==12 and all(r["ids"]==want for r in mask),"native ID drift")
        for mode in ("tiled","vector"):
            trials=[r for r in mask if r["mode"]==mode]
            check([r["rep"] for r in trials]==list(range(count)),"replicates")
            for r in trials:
                check(0<r["prompt_gpu_ms"]<=r["prefill_ms"]<r["ms"] and
                      0<r["gpu_ms"]<=r["ms"] and
                      abs(11000/(r["ms"]-r["prefill_ms"])-r["decode_tps"])<1e-6,"timers")
            kept=trials[1:] if count>1 else trials
            print(n,mode,"prefill ms",median(x["prefill_ms"] for x in kept),
                  "decode tok/s",median(x["decode_tps"] for x in kept))
        hashes={x.split()[-1] for x in native if x.startswith(f"start {n} ")}
        other={x.split()[-1] for x in controls if x.startswith("start ") and x.split()[2]==str(n)}
        check(len(hashes)==1 and hashes==other,"prompt mismatch")
        control=[ast.literal_eval(x.split(" IDs ")[1].split(" agreement")[0]) for x in controls
                 if x.startswith("llama.cpp ") and x.split()[2]==str(n)]
        check(len(control)==(2 if n==4096 else 1),"control runs")
        print(n,"independent matching IDs", [sum(a==b for a,b in zip(want,y,strict=True)) for y in control])
    for n in (128,4096):
        pairs=[re.match(r"recall \d+ expected (\d+) received (.+) exact (True|False) IDs ",x)
               for x in recall if x.startswith(f"recall {n} ")]
        check(len(pairs)==2 and all(pairs) and len({x[1] for x in pairs})==2,"probe coverage")
        answers=[ast.literal_eval(x[2])==x[1] for x in pairs]
        check(answers==[x[3]=="True" for x in pairs],"recall classification")
        print(n,"recall exact",sum(answers),"of 2")
    small=read("4k")
    trials={}
    for line in small:
        if line.startswith("trial "):
            _,i,engine,payload=line.split(" ",3)
            r=json.loads(payload)
            check(0<r["first_ms"]<r["request_ms"] and abs(r["prompt_tps"]-4096000/r["first_ms"])<1e-6
                  and abs(r["decode_tps"]-11000/(r["request_ms"]-r["first_ms"]))<1e-6,"4k time")
            if int(i)>=0:
                trials.setdefault(int(i),{})[engine]=r
    check(len(trials)==6 and len({tuple(v) for v in trials.values()})==6,"order coverage")
    for name in ("tiled","vector","llama"):
        group=[t[name] for t in trials.values()]
        print("4K",name,"median",{a:round(median(r[a] for r in group),3) for a in group[0]})
        ts=[r["request_ms"] for r in group]
        print("range",min(ts),max(ts))
    print("PASS accounting, compare answer quality separately")


if __name__=="__main__":
    main()
