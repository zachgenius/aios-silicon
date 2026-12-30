"""Recompute paired ratios and exact token agreement from reviewed request logs."""
import ast
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from ir import check


def read(name):
    lines=(Path("results")/f"2026-12-27-{name}.txt").read_text().splitlines()
    check(lines[2]=="Clean working tree" and lines[-1]=="Suite exit=0","trace")
    rows=defaultdict(list)
    fixtures={}
    fp32={}
    for line in lines:
        if line.startswith("fixture "):
            _,case,sha,tail=line.split(" ",3)
            a,b=tail.removeprefix("native ").split(" llama ")
            check(json.loads(a)==json.loads(b) and len(json.loads(a))==32,"default IDs")
            fixtures[case]=(sha,json.loads(a))
        if line.startswith("f32_ids "):
            _,case,ids=line.split(" ",2)
            fp32[case]=json.loads(ids)
        if line.startswith("trial "):
            _,rep,case,n,k,tail=line.split(" ",5)
            body,hits=tail.split(" agreement ")
            measurements=json.loads(body)
            expected={"original","split","old_single","new_single","llama","llama_f32"}
            check(set(measurements)==expected and ast.literal_eval(hits)==dict.fromkeys(expected,32),"IDs")
            group=rows[int(n)]
            check(case=="fresh"+n and k=="32" and int(rep)==len(group),"case")
            if int(rep)%2:
                check(list(measurements)==list(reversed(group[-1])),"unpaired order")
            group.append(measurements)
    check(set(rows)=={32,128,512,4096} and len(fixtures)==4,"prompts")
    check(fp32=={k:v[1] for k,v in fixtures.items()},"FP32 IDs")
    return rows,fixtures


def summarize(name):
    rows,fixtures=read(name)
    print(name)
    for n,values in sorted(rows.items()):
        check(len(values)==6,"rounds")
        print("input",n)
        for key in ("old_single","new_single","original","split","llama","llama_f32"):
            times=[round(median(t[key][i] for t in values),3) for i in range(3)]
            print(key,times[:1] if "single" in key else times)
        for key,base,column in (("new_single","old_single",0),("new_single","llama",0),
                                ("new_single","llama_f32",0),("split","original",2),
                                ("split","llama",2),("split","llama_f32",2)):
            ratios=[t[key][column]/t[base][column] for t in values]
            print(key,base,column,"paired_pct",round(100*(median(ratios)-1),2),
                  "wins",sum(r<1 for r in ratios),"orders",
                  [round(100*(median(ratios[i::2])-1),2) for i in (0,1)])
    return fixtures


if __name__=="__main__":
    check(summarize("e529-compare")==summarize("e531-compare"),"changed fixtures")
    print("PASS paired orders, equal 32-token histories, both controls and builds")
