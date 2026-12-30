"""Check the idle follow-up with timestamps, independently of the live worker."""
from pathlib import Path
from statistics import median
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_review import check,state,summary
from resident_review import values

PROBE="dbd6453bb6e4beed18c5eb3ba986cea1cb406abaf668ea19e6ccc4fdf662af21"


def validate(rows):
    check([(x["prompt"],x["policy"]) for x in rows]==
          [(r,e) for r in range(8) for e in
           (("off","queue") if r%4 in (0,3) else ("queue","off"))],"policy order")
    for x in rows:
        state(x["before"])
        state(x["after"])
        check([w["delay"] for w in x["windows"]]==
              ([5,1.5] if x["prompt"]%2 else [1.5,5]),"window order")
        for w in x["windows"]:
            state(w["state"])
            check(w["delay"]*1000-.1<=w["elapsed"]<float("inf"),"early arrival")
            for key,k in (("setup",1),("times",33)):
                t=w[key]
                values("timeline",t,k)
                check(t[1]-t[7]-t[8]-t[2]-t[13]>=-.1,"wall coverage")


def report(rows):
    validate(rows)
    print("median ms: wall, worker, GPU, prompt, between passes, tail, outside passes,"
          " encode, submit to GPU, before reset, reset, reset to prompt, after, wakeup, commit")
    for d in (1.5,5):
        groups={}
        for e in ("off","queue"):
            t=[w["times"] for x in rows if x["policy"]==e for w in x["windows"] if w["delay"]==d]
            groups[e]=t
            print(d,e,*[round(median(col),5) for col in zip(*t,strict=True)])
            print("reset to prompt >10 ms",sum(v[11]>10 for v in t),"of",len(t),
                  "max abs worker residual",round(max(abs(v[1]-v[7]-v[8]-v[2]-v[13]) for v in t),6))
        for i in (0,2,3,5,8,11,14):
            delta=[a[i]-b[i] for a,b in zip(groups["queue"],groups["off"],strict=True)]
            print(d,"queue minus off",i,"median min max",summary(delta),
                  "lower",sum(v<0 for v in delta),"of",len(delta))
    print("pressure levels",sorted({w["state"]["pressure"] for x in rows for w in x["windows"]}),
          "swapout change",rows[-1]["after"]["swapouts"]-rows[0]["before"]["swapouts"])


def load(path):
    lines=Path(path).read_text().splitlines()
    check("Clean working tree" in lines and lines[-1]=="Suite exit=0","trace header")
    check("PASS matched boundaries, calibrated clocks and all greedy IDs" in lines and
          lines.count("checked 0 timeline requests 5 IDs 69")==16 and
          lines.count("worker 0 timeline "+PROBE)==16,"audit or timing worker")
    rows=[json.loads(s.removeprefix("boundary ")) for s in lines if s.startswith("boundary ")]
    check([s.split()[1] for s in lines if s.startswith("residency ")]==
          [x["policy"] for x in rows],"recorded policies")
    return rows


if __name__=="__main__":
    check(len(sys.argv)>1,"supply trace paths")
    for path in sys.argv[1:]:report(load(path))
