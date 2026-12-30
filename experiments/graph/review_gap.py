"""Audit the retained engine, interleaving and all repeat measurements offline."""
from pathlib import Path
from statistics import median
from itertools import permutations
import ast
import json
import re
from ir import check


def trace(stage):
    path=Path("results")/("2026-12-23-graph-"+stage+".txt")
    s=path.read_text()
    check("Clean working tree" in s and s.endswith("Suite exit=0\n"),stage)
    return s.splitlines()


def panel(stage,names,steps):
    rows={}
    lines=trace(stage)
    key="request_ms" if steps==11 else "total_ms"
    for s in lines:
        if s.startswith("trial "):
            _,rep,k,payload=s.split(" ",3)
            row=json.loads(payload)
            ms=row[key]
            start=row["first_ms"]
            check(0<start<ms and abs(row["decode_tps"]-steps*1000/(ms-start))<1e-6,"decode")
            if steps==11:
                check(abs(row["prompt_tps"]-4096000/start)<1e-6,"prefill")
            group=rows.setdefault(int(rep),{})
            check(k in names and k not in group,"duplicate sample")
            group[k]=row
    check(sorted(rows)==list(range(-1,6)) and set(rows.pop(-1))==set(names),"warmup")
    check({tuple(r) for r in rows.values()}==set(permutations(names)),"order coverage")
    med={}
    for k in names:
        trials=[r[k] for r in rows.values()]
        med[k]={p:median(t[p] for t in trials) for p in trials[0]}
        print(stage,k,"median",med[k])
    x,y,z=names
    if steps==11:
        check(any(s.startswith("PASS 18 matched") for s in lines),"replies")
        gap=med[y][key]-med[z][key]
        print(stage,"gap closed %",100*(med[y][key]-med[x][key])/gap,
              "remaining ms",med[x][key]-med[z][key],
              "latency premium %",100*(med[x][key]/med[z][key]-1))
        for k in (y,z):
            ratios=[r[k][key]/r[x][key] for r in rows.values()]
            print(stage,k,"paired ratio",median(ratios),"candidate wins",sum(v>1 for v in ratios))
    else:
        outputs=[ast.literal_eval(s.split(" ids ")[1]) for s in lines if " ids [" in s]
        check(len(outputs)==3 and all(len(x)==64 and x==outputs[0] for x in outputs),"long decode")
        print("64 IDs matched across all three controls")


def main():
    h=next(s.split()[0] for s in trace("final-build") if s.endswith("e122/window") and re.match("[a-f0-9]{64} ",s))
    for stage in ("final-check","final-4k","gap-kv","gap-regression"):
        check(any(h in s for s in trace(stage)),stage+" binary")
    first=trace("final-4k")
    for item in ("request ","llama ","tiled "):
        line=next(s for s in first if s.startswith(item))
        check(line in trace("gap-4k"),"baseline drift")
    for stage in ("gap-4k","final-4k","gap-confirm"):
        panel(stage,("candidate","tiled","llama"),11)
    confirm=trace("gap-confirm")
    for item in ("request ","llama ","tiled "):
        check(next(s for s in first if s.startswith(item)) in confirm,"confirmation control")
    alt=next(s.split()[1] for s in confirm if s.startswith("candidate "))
    other=trace("gap-square-check")
    check(any(alt in s for s in other) and any(alt in s for s in trace("gap-square")),"alternate image")
    for prefix in ("scores ","baseline-scores "):
        e=[float(s.split()[5]) for s in other if s.startswith(prefix)]
        check(len(e)==14 and max(e)<1e-4,"alternate source")
    check(sum(" exact True " in s for s in other)==4 and
          any(s.startswith("PASS 72 full") for s in other),"alternate recall and 4K")
    print("alternate verified",alt)
    panel("gap-kv",("aios","f16","f32"),63)
    lines=trace("final-check")
    for k in ("scores","baseline-scores"):
        err=[float(s.split()[5]) for s in lines if s.startswith(k+" ")]
        check(len(err)==14 and max(err)<1e-4,"source")
        print(k,"max source error",max(err))
    recall=[s.split() for s in lines if s.startswith("recall ")]
    check(len(recall)==4 and all(a[3]==ast.literal_eval(a[5]) and a[7]=="True" for a in recall)
          and len({(a[1],a[3]) for a in recall})==4,"recall")
    errors=[float(s.split()[3]) for s in trace("gap-regression") if re.match(r"^\d+ relative L2 ",s)]
    check(len(errors)==6 and max(errors)<1e-4,"long rows")
    print("PASS",h,"max relative L2 vs E108",max(errors),"recall 4/4")

if __name__=="__main__":
    main()
