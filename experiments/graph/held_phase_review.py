"""Apply the E391 interference screen to serial held-prompt phase blocks."""
from math import isfinite
from pathlib import Path
from statistics import median
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_review import check,times,state,summary,PROMPTS,LENGTHS
from phase_stats import KEYS,order,panel


def group(rows):
    check([(x["round"],x["mode"]) for x in rows]==
          [(r,m) for r in range(6) for m in order(r)],"launch order")
    paired={}
    for x in rows:
        r=x["round"]
        m=x["mode"]
        ids=[(r+i)%8 for i in range(8)]
        if r%2:ids.reverse()
        check(x["indices"]==ids and len(x["times"])==8,"prompt coverage")
        state(x["before"])
        state(x["after"])
        for i,t in zip(ids,x["times"],strict=True):
            times(t[:3])
            if m in ("sample","old"):
                check(len(t)==7 and all(isfinite(v) for v in t),"phase count")
                gpu,first,gap,tail,outside=t[2:]
                check(first>0 and gap>=0 and tail>0 and outside>=-.002*gpu-1.e-6
                      and abs(gpu-first-gap-tail-outside)<.000005,"phase span")
            else:
                check(len(t)==3 and (m!="llama" or t[1]>t[2]),"control timing")
            paired.setdefault((r,i),{})[m]=t
    return [(r,PROMPTS[i],LENGTHS[i],33,v) for (r,i),v in paired.items()]


def report(rows):
    trials=group(rows)
    accepted=panel("isolated held",trials)
    for m in KEYS:
        blocks=[sum(t[0] for t in x["times"]) for x in rows if x["mode"]==m]
        print(m,"sum request ms median min max",summary(blocks))
    # Keep the residual explicit. GPU passes and the llama.cpp client use
    # different clocks and the measured worker differs from the original.
    components=[]
    for _,_,_,_,v in trials:
        whole=v["base"][0]-v["llama"][0]
        prompt=v["sample"][3]-v["llama"][2]
        tail=v["sample"][5]-(v["llama"][1]-v["llama"][2])
        components.append((whole,prompt,tail,whole-prompt-tail))
    for name,values in zip(("wall","first","tail","residual"),zip(*components),strict=True):
        rounds=[median(values[j:j+8]) for j in range(0,48,8)]
        print(name,"ms median min max",summary(values),"round medians",*[round(v,4) for v in rounds])
    print("interpretation", "screen passed" if accepted else "diagnostic only")
    print("pressure levels",sorted({x[k]["pressure"] for x in rows for k in ("before","after")}),
          "swapout change",rows[-1]["after"]["swapouts"]-rows[0]["before"]["swapouts"])


def load(path):
    lines=Path(path).read_text().splitlines()
    check("Clean working tree" in lines and lines[-1]=="Suite exit=0","trace header")
    check("PASS isolated blocks, verified routes, single submissions and greedy IDs" in lines,
          "live checks")
    check([s for s in lines if s.startswith("checked ")]==
          [f"checked 0 {m} requests 9 IDs 265" for r in range(6) for m in order(r)],
          "checked IDs")
    return [json.loads(s.removeprefix("phase_block ")) for s in lines if s.startswith("phase_block ")]


if __name__=="__main__":
    check(len(sys.argv)>1,"supply trace paths")
    for path in sys.argv[1:]:report(load(path))
