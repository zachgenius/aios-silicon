"""Reconstruct paired medians from retained raw request data, excluding warmups."""
import ast
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import median

from check import check
from review import panel, NAMES, Text

def trace(tag):
    path=Path(f"results/2026-12-23-{tag}.txt")
    lines=path.read_text().splitlines()
    check(lines[-1]=="Suite exit=0" and lines.count("Clean working tree")==1,tag)
    return lines


def paired(tag,modes):
    lines=trace(tag)
    cases=ast.literal_eval(next(s[6:] for s in lines if s.startswith("cases ")))
    check([s.split()[1] for s in lines if s.startswith("begin ")]==modes+modes[::-1],"order")
    histories={}
    records=defaultdict(list)
    group=-1
    proposal=None
    for line in lines:
        if line.startswith("begin "):
            group+=1
            active=line.split()[1]
        if line.startswith("draft proposed="):
            proposal=list(map(int,re.findall(r"\d+",line)))
        if not line.startswith("trial "):
            continue
        r=json.loads(line[6:])
        i=r["prompt"]
        ids,limit=cases[i]
        check(r["n"]==len(ids) and len(r["out"])==limit and r["mode"]==active,"request shape")
        check(histories.setdefault(i,r["out"])==r["out"],"output mismatch")
        check(r["wall"]+.02>=r["first"]+r["decode"] and r["first"]>0 and
              r["decode"]>=0 and math.isfinite(r["wall"]),"time")
        if active=="draft":
            check(proposal is not None and proposal[-1]==limit and
                  proposal[1]+proposal[3]==limit-1,"draft count")
            r["draft"]=proposal
            proposal=None
        records[group].append(r)
    for g,mode in enumerate(modes+modes[::-1]):
        rows=records[g]
        check(sorted((r["trial"],r["prompt"]) for r in rows)==
              [(t,i) for t in range(3) for i in range(len(cases))],"coverage")
        normal=[r for r in rows if r["prompt"]<3]
        print(tag,g,mode,"first/client/decode",metrics(normal))
    for mode in modes:
        rows=[r for block in records.values() for r in block if r["mode"]==mode]
        for i,(ids,limit) in enumerate(cases):
            group=[r for r in rows if r["prompt"]==i]
            extra=""
            if mode=="draft":
                counts={tuple(r["draft"]) for r in group}
                check(len(counts)==1,"inconsistent draft")
                extra="proposal/accepted/rejections/calls/length "+str(next(iter(counts)))
            print(mode,len(ids),metrics(group),extra.strip() or "-")
        print("pooled normal",mode,metrics([r for r in rows if r["prompt"]<3]))
    print(tag,"matched",sum(map(len,records.values())))


def metrics(rows):
    return tuple(round(median(v),3) for v in (
        [r["first"] for r in rows],
        [len(r["out"])*1000/r["wall"] for r in rows],
        [1000*(len(r["out"])-1)/r["decode"] if len(r["out"])>1 else 0 for r in rows]))


if __name__=="__main__":
    paired("prefill",["original","batch"])
    paired("gpu-groups",["batch","gpu1","gpu4"])
    paired("draft",["batch","draft"])

    for tag,modes,count in [("prefill-check",["original","batch"],28),
                            ("gpu-check",["batch","gpu1","gpu4"],105),
                            ("draft-check",["batch","draft"],205)]:
        lines=trace(tag)
        captures=[line.split(maxsplit=4) for line in lines if " decisions " in line]
        check([c[0] for c in captures]==modes and len({c[3] for c in captures})==1,"digest")
        check(all(int(c[1])==count and sum(map(len,ast.literal_eval(c[4])))==count
                  for c in captures),"decision count")
        check("All captured logits identical" in lines,"capture gate")
        print(tag,count,"identical full-vocabulary decisions")
    seg=[s.split() for s in trace("segment") if s.startswith("segment ")]
    check(len(seg)==60,"segment trials")
    for g,mode in enumerate(("tile","hybrid","hybrid","tile")):
        a=seg[g*15:g*15+15]
        check(all(row[1:4]==[str(g+1),mode,str(i)] and 0<float(row[4])<math.inf
                  for i,row in enumerate(a)),"segment order or time")
        print("segment",g+1,mode,"median_us",median(float(r[4]) for r in a))
    # Static model bytes for one target forward. Neither cache misses nor bandwidth.
    active=experts=0
    for line in Path("build/q4/layout.hpp").read_text().splitlines():
        if not line.startswith('{"'):
            continue
        name,meta=line[2:].split('",{')
        if name.startswith(("blk.40.","per_layer_","token_embd")) or "indexer." in name:
            continue
        w,h,n,kind,offset,length=map(int,re.findall(r"\d+",meta))
        if n!=1:
            check(n==256 and "_exps." in name,"expert layout")
            length=length//n*8
            experts+=length
        active+=length
    print("logical bytes excluding host embeddings",active,"routed experts",experts)
    tok=Text()
    rows=[]
    for name,order in (("bench",NAMES),("reverse",NAMES[::-1])):
        group=panel(f"results/2026-12-23-final-{name}.txt",order,tok)
        check(all(r["n"]==32 and r["after"]==31 and r["stop"]=="length" and
                  r["wall"]+.02>=r["first"]+r["decode"] for r in group),"end to end clocks")
        rows+=group
    for mode in NAMES:
        a=[r for r in rows if r["engine"]==mode]
        print("final",mode,"first/client/decode",
              round(median(r["first"] for r in a),2),
              round(median(1000*r["n"]/r["wall"] for r in a),2),
              round(median(1000*r["after"]/r["decode"] for r in a),2))
    from paired import summarize
    summarize([json.loads(s[5:]) for s in trace("paired") if s.startswith("pair ")])
    print("Review PASS")
