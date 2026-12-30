"""Replay the E243/244 timings and verify pairing using only tracked traces."""
from pathlib import Path
from statistics import median
import math
import re

def check(ok, message):
    if not ok:
        raise ValueError(message)


def trace(name):
    data = Path("results", "2026-12-24-e244-"+name+".txt").read_text()
    check("Clean working tree" in data and data.rstrip().endswith("Suite exit=0"), name)
    print(name, data.splitlines()[1])
    return data


def pairs(data, prefix, index, count, columns):
    rows = {}
    for line in data.splitlines():
        if not line.startswith(prefix+" "):
            continue
        j, key, *samples = line[len(prefix)+1:].split()
        key = int(j), key
        check(key not in rows, "duplicate sample")
        row = list(map(float, samples))
        check(len(row) == columns and all(0<x<math.inf for x in row), "timers")
        rows[key] = row
    check(len(rows)==count*3, "coverage")
    def values(key,c):
        return [rows[j,key][c] for j in range(index,index+count)]
    return values


def compare(a,b):
    saved = [x-y for x,y in zip(a,b,strict=True)]
    return [round(median(a),4),round(median(b),4),round(median(saved),4),
            sum(d>0 for d in saved),round(median([x/y for x,y in zip(a,b,strict=True)]),4)]


def review():
    build, gate, panel = [trace(name) for name in ("build","check","time")]
    binary = re.search(r"^binary \d+ ([a-f0-9]{64})$",build,re.M)[1]
    check("trial binary "+binary in gate and "worker both "+binary in panel and
          "worker rope "+binary in panel, "different deployments")
    scores = re.findall(r"^(?:base|both|rope) 149 ([a-f0-9]{64})$",gate,re.M)
    check(len(scores)==3 and len(set(scores))==1 and gate.count("rejected ")==7, "gate")
    check(all(f"summary {n} {key} match 32 " in panel for n in (21,256,4096)
              for key in ("selected","rope","both")), "greedy histories")
    sizes = {name:int(length) for name,length in
             re.findall(r"^(row|tile|rope) (\d+) [a-f0-9]{64}$",build,re.M)}
    check(sizes==dict(rope=32831*256*4,row=151936*4096*4,tile=151936*4096*4),"table bytes")
    print("total table bytes",sum(sizes.values()),"token record",4096*4,"position record",256*4)
    print("medians reference lookup saved paired_wins median_ratio")
    for shape in ("row","tile"):
        v = pairs(build,"isolated "+shape,1,15,1)
        for mode,name in (("1","rope"),("2","both")):
            print(shape,name,"microseconds",*compare(v("0",0),v(mode,0)))
    for n in (4096,256,21):
        v = pairs(panel,"trial "+str(n),0,6,4)
        for name in ("rope","both"):
            for j,col in enumerate(("first","decode","wall","first_GPU")):
                print(n,name,col,"ms",*compare(v("selected",j),v(name,j)))
    print("PASS matching binary, scores, histories and paired trials")


if __name__=="__main__":
    review()
