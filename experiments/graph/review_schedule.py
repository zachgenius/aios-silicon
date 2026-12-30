"""Audit every E97 sample without loading a model."""
import json
from pathlib import Path
from statistics import median
import sys
import math


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def review(rows):
    expected={(r,t,r%2 if t!=2 else 1-r%2) for r in range(4) for t in (1,2,3)}
    keys=["plain","vector","batch","replay","specialized","external"]
    check(len(rows)==len(expected)*len(keys),"sample count")
    ids={}
    totals={}
    # A paired subtraction is a noisy estimate for single-submission requests.
    for name in keys:
        data=[r for r in rows if r["name"]==name]
        check({(r["panel"],r["trial"],r["prompt"]) for r in data}==expected,"trial coverage")
        times={}
        decode=[]
        for r in data:
            check(len(r["ids"])==12 and ids.setdefault(r["prompt"],r["ids"])==r["ids"],"greedy ID drift")
            check(0<r["first"] and 0<r["total"] and math.isfinite(r["first"]+r["total"]),"latency")
            check(name in ("replay","specialized") or r["total"]>r["first"],"phase timing")
            times[r["panel"],r["trial"]]=r["total"]
            if r["total"]>r["first"]:
                decode.append(11000/(r["total"]-r["first"]))
        totals[name]=times
        print(name,"first_ms",round(median(r["first"] for r in data),3),
              "request_ms",round(median(times.values()),3),
              "range_ms",round(min(times.values()),3),round(max(times.values()),3),
              "decode_tps",round(median(decode),3),"samples",len(decode),
              "request_tps",round(median(12000/t for t in times.values()),3))
    for before,after in (("plain","vector"),("vector","batch"),("batch","replay"),("plain","replay")):
        ratios=[t/totals[after][k] for k,t in totals[before].items()]
        print(before,after,"median paired request speedup",round(median(ratios),3),
              "wins",sum(r>1 for r in ratios),"of",len(ratios))
    print("PASS",len(rows),"requests, two prompts, all 12 greedy IDs matched")


if __name__=="__main__":
    text=Path(sys.argv[1]).read_text()
    check("Clean working tree" in text and text.endswith("Suite exit=0\n"),"trace")
    review([json.loads(s[6:]) for s in text.splitlines() if s.startswith("trial ")])
