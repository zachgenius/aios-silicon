"""E368. Matched resident requests. Require exact outputs even during warmup."""
from pathlib import Path
from statistics import median as med
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from match35_check import cases,workers,ask,ENGINES,check,MODEL,digest


def sample(procs,row,shift,engines=ENGINES):
    # Each of four shifts puts each engine in every slot and balances ordered neighbours.
    result = {}
    for j in (0,1,3,2):
        key = engines[(shift+j)%4]
        out,stats = ask(procs,key,row)
        check(out==row[2],f"divergence {key} {row[0]}")
        result[key] = stats
    return result


def show(tag,row,data):
    print("trial",tag,row[0],len(row[1]),len(row[2]),
          " ".join(k+"="+",".join(f"{x:.5f}" for x in v) for k,v in data.items()))


def report(shape,results,engines=ENGINES):
    for key in engines:
        wall,*other = list(zip(*(r[key] for r in results),strict=True))
        baseline = [r["default"][0] for r in results]
        print(shape,key,"medians",*(round(med(x),4) for x in (wall,*other)),
              "wall range",round(min(wall),4),round(max(wall),4),
              "paired wall/default",round(med(a/b for a,b in zip(wall,baseline)),4),
              "wins",sum(a<b for a,b in zip(wall,baseline)),"of",len(wall))


def feedback(n,k,records):
    pairs = list(zip(records[n,k],records[n,1],strict=True))
    def step(key,i=0):
        return [(a[key][i]-b[key][i])/(k-1) for a,b in pairs]
    for key in ENGINES:
        t = step(key)
        check(min(t)>0,"nonpositive feedback estimate")
        ref = step("default")
        direct = ([(a[key][1]-a[key][2])/(k-1) for a,b in pairs]
                  if key in ENGINES[2:] else step(key,2))
        print("feedback",n,k,key,"paired ms",*(round(x,4) for x in t),
              "median",round(med(t),4),"tokens/s",round(1000/med(t),3),
              "llama direct or AIOS GPU ms",round(med(direct),4),
              "paired ratio vs default",round(med(a/b for a,b in zip(t,ref)),4))
        for other in ENGINES[2:] if key in ENGINES[:2] else ():
            full = [a[key][0]-a[other][0] for a,b in pairs]
            first = [b[key][0]-b[other][0] for a,b in pairs]
            rest = [x-y for x,y in zip(full,first)]
            print("delta ms",n,k,key,"minus",other,"median total,first,rest",
                  *(round(med(x),3) for x in (full,first,rest)))


def main():
    check(digest(MODEL)=="fa49d3e10c862b249af8daed62cf22e5772b1e4f8ccd0dfeaaf70051563254b8","export drift")
    print("warm resident client ms,internal ms,GPU or llama first ms,llama pick ms,llama clear ms")
    print("load",os.getloadavg())
    panel = cases()
    held = panel.pop("held")
    records = {key:[] for key in panel}
    extra = []
    with workers() as procs:
        for j,rows in enumerate(panel.values()):
            sample(procs,rows[0],j)
        print("warmup exact",len(panel),"per engine")
        for r in range(8):
            shapes = list(panel)
            if (r//2+r%2)%2:
                shapes.reverse()
            for shape in shapes:
                row = panel[shape][r%2]
                data = sample(procs,row,r//2+list(panel).index(shape)+r%2)
                show(r,row,data)
                records[shape].append(data)
        for shape,results in records.items():
            report(shape,results)
        for n,k in ((6,59),(32,33)):
            feedback(n,k,records)
        for r in range(2):
            for j in (range(8) if r==0 else reversed(range(8))):
                data = sample(procs,held[j],j+2*r)
                show("held"+str(r),held[j],data)
                extra.append(data)
        report("held",extra)
    print("load",os.getloadavg())
    print("PASS 5 warmups, 40 matched trials and 16 held requests per engine, all greedy IDs exact")


if __name__=="__main__":
    main()
