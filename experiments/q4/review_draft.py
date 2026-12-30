"""Audit retained E64–E70 trials using stdlib and the compiled tokenizer."""
from collections import defaultdict
from pathlib import Path
import json
import re
from statistics import median
from lab import check, summarize
from review import panel, NAMES, Text


def record(name):
    path=Path(f"results/2026-12-23-{name}-64.txt")
    lines=path.read_text().splitlines()
    check("Clean working tree" in lines and lines[-1]=="Suite exit=0","incomplete "+name)
    print(name,lines[1])
    return path,lines


def lab(stage,modes,trials,decisions=None):
    _,lines=record(stage)
    if decisions:
        check(any(s.startswith(f"exact logits {modes} {decisions} ") for s in lines),"score comparison")
    rows=[]
    details=defaultdict(list)
    timings=stats=adapt=None
    for s in lines:
        if s.startswith("df width="):
            timings=list(map(float,re.findall(r"[0-9.]+",s)))
        if s.startswith("draft proposed="):
            stats=list(map(int,re.findall(r"[0-9]+",s)))
        if s.startswith("adaptive baseline"):
            adapt=int(s.split("=")[-1])
        if s.startswith("sample "):
            r=json.loads(s[7:])
            mode=r["mode"]
            check(mode==modes[(r["trial"]+r["prompt"]+len(rows))%len(modes)],"rotation")
            check(len(r["ids"])=={"routed":8,"fusion-check":10,"width":17,
                  "journal":13,"flash-pairs":12,"adaptive":12}[stage],"length")
            check(r["wall"]+.01>=r["first"]+r["decode"]>0,"time")
            width=mode>>18
            if width:
                check(timings and timings[0]==width and min(timings[1:])>0,"no draft execution")
                p,a,rejected,calls,n=stats
                check(n==len(r["ids"]) and a+calls==n-1 and a<=p and rejected<=p,"draft accounting")
                if width==9:
                    check(adapt in (0,2,4),"missing adaptive decision")
                details[width].append((timings,stats,adapt))
            rows.append(r)
            timings=stats=adapt=None
    summarize(rows,modes,3,trials)
    for width,info in details.items():
        print("width",width,"median cycles, draft, verify, selection+commit ms",
              [round(median(x),3) for x in zip(*(a[1:] for a,b,c in info))],
              "proposed/accepted/rejected/calls/ids",[sum(x) for x in zip(*(b for a,b,c in info))],
              "final widths",[c for a,b,c in info if c is not None])


def policy():
    _,lines=record("policy")
    modes=defaultdict(list)
    for line in lines:
        if line.startswith("policy "):
            mode=line.split()[1]
        elif line.startswith("policy_row "):
            modes[mode].append(json.loads(line.split(" ",1)[1]))
    check(set(modes)=={"auto","all"},"policies")
    for mode,rows in modes.items():
        check(len(rows)==9 and len({(r["prompt"],r["trial"]) for r in rows})==9,"policy count")
        check(all(0<r["cycles"]<=r["draft"] and r["accepted"]<=r["draft"] and r["after"]==31 for r in rows),"cycles")
        print(mode,"median decode",round(median(31000/r["decode"] for r in rows),3),
              "cycles/accepted/draft",*[sum(r[k] for r in rows) for k in ("cycles","accepted","draft")])


def engines():
    rows=[]
    tok=Text()
    for name,order in (("bench",NAMES),("reverse",NAMES[::-1])):
        path,_=record(name)
        group=panel(path,order,tok)
        check(all(r["after"]==31 and r["n"]==32 and r["stop"]=="length" and
                  r["wall"]+.01>=r["first"]+r["decode"] for r in group),"engine clocks")
        rows+=group
    for name in NAMES:
        subset=[r for r in rows if r["engine"]==name]
        check(len(subset)==18,"engine count")
        print(name,"first_ms/decode_tps/client_tps",*[round(median(x),3) for x in
              ([r["first"] for r in subset],[31000/r["decode"] for r in subset],
               [32000/r["wall"] for r in subset])])
        print("identical texts",sum(a["digest"]==b["digest"] for a,b in
              zip(subset,[r for r in rows if r["engine"]=="target"])))
        if name=="splash":
            print("cycles/accepted/draft",*[sum(r[k] for r in subset) for k in ("cycles","accepted","draft")])


if __name__=="__main__":
    policy()
    lab("routed",[5,69,133,197],4,34)
    lab("fusion-check",[5,197],4,18)
    lab("width",[5,2069,66069,66581,67605],3,60)
    lab("journal",[79893,210965],2)
    check(any(s.startswith("exact logits [5, 198677] 10 ") for s in record("journal-mini")[1]),"decay regression")
    check(any(s.startswith("exact logits [5, 67605, 198677, 202773, 215061, 227349] 39 ")
              for s in record("journal")[1]),"journal scores")
    for stage in ("flash-debug","flash-check"):
        lines=record(stage)[1]
        check(any("CPU five-layer draft reference positions=7" in s and float(s.split("=")[-1])<.002
                  for s in lines),"CPU reference")
        check(any(s.startswith("exact logits ") for s in lines),"target scores")
    lab("flash-pairs",[5,524293,1048581,2097157],4)
    lab("adaptive",[5,524293,2359301],3,58)
    lines=record("flash-release")[1]
    hashes={s.split()[0]:s.split()[3] for s in lines if " 106 decisions " in s}
    check("All captured logits identical" in lines and set(hashes)=={"batch","df8","dfauto"} and
          len(set(hashes.values()))==1,"standalone captures")
    check(any(s.startswith("df width=8 cycles=") and "cycles=0 " not in s for s in lines) and
          any(s.startswith("df width=9 cycles=") and "cycles=0 " not in s for s in lines),"draft inactive")
    check(any("Qwen4 CPU protocol PASS" in s for s in lines),"protocol")
    check(any("E53 PASS 25 of 25" in s for s in record("verify")[1]),"oracle")
    engines()
    print("E64–E70 audit PASS")
