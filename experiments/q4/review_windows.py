"""Offline audit of the native Qwen4 verification experiments."""
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median

import lab
import windows
from study import check


def record(stage):
    lines=Path(f"results/2026-12-23-{stage}-71.txt").read_text().splitlines()
    check("Clean working tree" in lines and lines[-1]=="Suite exit=0",stage)
    print(stage,next(s for s in lines if s.startswith("Source ")))
    return lines


def ratio(label,values):
    print(label,"median paired ratio",round(median(values),4),"wins",
          sum(x>1 for x in values),"of",len(values))


def windows_run(stage,modes,rounds,widths=(2,4,8),prompts=3):
    lines=record(stage)
    expected=[(i,w) for i in range(prompts) for w in widths]
    runs=defaultdict(dict)
    cases=[]
    active=False
    for line in lines:
        if not line.startswith(("case ","input ","hist ","trial ","done ")):
            continue
        data=line.split()[1:]
        if line.startswith("case "):
            check(not active,"unfinished window")
            active=True
            i,w=map(int,data)
            cases.append((i,w))
            layers=[]
            inputs=trials=0
            continue
        check(active,"stray data")
        if line.startswith("input "):
            check(len(data)==w and all(0<=int(x)<248320 for x in data),"draft window")
            inputs+=1
        elif line.startswith("hist "):
            width,layer,kind,*h=map(int,data)
            check(width==w and kind in (8,14) and min(h)>=0 and not any(h[w:]),"routes")
            layers.append(layer)
        elif line.startswith("trial "):
            t,v=map(int,data[:2])
            check(t==trials//len(modes) and v==modes[(t+trials)%len(modes)],"window rotation")
            runs[w,v][i,t]=float(data[3])
            trials+=1
        else:
            check(data==[str(w)] and inputs==1 and layers==list(range(40)),"incomplete routing")
            check(trials==rounds*len(modes),"missing trials")
            active=False
    check(not active and cases==expected,"windows")
    windows.summarize(lines,modes,rounds,len(expected))
    if stage=="combo":
        for w in widths:
            for v in modes[2:]:
                ratio(f"width {w} 28 vs {v}",[x/runs[w,v][k] for k,x in runs[w,28].items()])


def by_prompt(rows,modes,rounds):
    data={(r["mode"],r["prompt"],r["trial"]):r for r in rows}
    for m in modes[1:]:
        for metric in ("decode","wall"):
            values=[median(data[5,i,t][metric]/data[m,i,t][metric] for t in range(rounds))
                    for i in range(3)]
            print(m,metric,"vs direct by prompt",[round(x,3) for x in values])


def generation(lines,w):
    old=5+(w<<18)
    new=old+(1<<22)
    modes=[5,old,new]
    timings=stats=None
    rows=[]
    group=defaultdict(dict)
    for line in lines:
        if line.startswith("df width="):
            timings=list(map(float,re.findall(r"[0-9.]+",line)))
        elif line.startswith("draft proposed="):
            stats=list(map(int,re.findall(r"\d+",line)))
        elif line.startswith("sample "):
            r=json.loads(line[7:])
            m=r["mode"]
            i,t=r["prompt"],r["trial"]
            check(m==modes[(t+i+len(rows))%3],"rotation")
            check(len(r["ids"])==12 and min(r["first"],r["decode"])>0 and
                  r["wall"]+.01>=r["first"]+r["decode"],"response")
            if m!=5:
                width,cycles,predict,verify,commit,v=timings
                check(width==w and v==(63 if m==new else 0) and
                      min(cycles,predict,verify,commit)>0,"verifier")
                p,a,rejected,calls,n=stats
                check(n==12 and a+calls==n-1 and a<=p and rejected<=cycles<=calls,"accounting")
                r.update(predict=predict,verify=verify,commit=commit,cycles=cycles,stats=stats)
            timings=stats=None
            group[m][i,t]=r
            rows.append(r)
    print("width",w)
    lab.summarize(rows,modes,3,3)
    by_prompt(rows,modes,3)
    for k,x in group[new].items():
        y=group[old][k]
        check(x["stats"]==y["stats"] and x["cycles"]==y["cycles"],"draft drift")
        check(x["ids"]==group[5][k[0],0]["ids"],"prompt drift")
    for metric in ("verify","decode","wall"):
        ratio("old/fast "+metric,[group[old][k][metric]/x[metric] for k,x in group[new].items()])
    for mode in (old,new):
        data=list(group[mode].values())
        print(mode,"median prediction, verification, selection+commit ms",
              [round(median(r[m] for r in data),3) for m in ("predict","verify","commit")],
              "total proposed/accepted/rejections/calls/ids",[sum(c) for c in zip(*(r["stats"] for r in data))])


def holdout():
    lines=record("df-holdout")
    modes=[5]+[5+(w<<18)+(1<<22) for w in (2,4,9)]
    check(any(s.startswith(f"exact logits {modes} 36 ") for s in lines),"holdout scores")
    rows=[]
    final=[]
    for line in lines:
        if line.startswith("adaptive baseline_tokens="):
            choice=int(line.split("=")[-1])
        elif line.startswith("df width="):
            width,cycles,predict,verify,commit,v=map(float,re.findall(r"[0-9.]+",line))
        elif line.startswith("sample "):
            r=json.loads(line[7:])
            m=r["mode"]
            check(m==modes[(r["prompt"]+r["trial"]+len(rows))%4],"holdout rotation")
            check(len(r["ids"])==12 and r["wall"]+.01>=r["first"]+r["decode"]>0,"holdout")
            if m!=5:
                check(width==((m>>18)&15) and min(cycles,predict,verify,commit)>0 and v==63,
                      "inactive draft")
                if m==modes[-1]:
                    check(choice in (0,2,4),"adaptive choice")
                    final.append(choice)
            width=choice=None
            rows.append(r)
    lab.summarize(rows,modes,3,4)
    by_prompt(rows,modes,4)
    print("final widths",final)


def main():
    windows_run("routes",[0,1],0)
    windows_run("expert-pairs",[0,2,3],6)
    windows_run("shared-weights",[0,4,8,16,28],5)
    windows_run("tails",[0,28,31,60,63],0,(3,5,6,7),1)
    windows_run("combo",[0,28,31,60,63],5)
    lines=record("verify-fast")
    modes=[5]+[5+(w<<18)+(flag<<22) for w in (2,4,8) for flag in (0,1)]
    check(any(s.startswith(f"exact logits {modes} 52 ") for s in lines),"exact verification")
    for w in (2,4,8):
        for v in (0,63):
            calls=[s for s in lines if s.startswith(f"df width={w} cycles=") and s.endswith(f" variant={v}")]
            check(len(calls)==7 and sum("cycles=0 " not in s for s in calls)==6,"draft coverage")
    lines=record("df-compare")
    starts=[i for i,line in enumerate(lines) if line.startswith("cohort ")]
    check([lines[i] for i in starts]==["cohort 2","cohort 4","cohort 8"],"cohorts")
    for w,i,j in zip((2,4,8),starts,starts[1:]+[len(lines)]):
        generation(lines[i:j],w)
    holdout()
    lines=record("flash-release")
    check("All captured logits identical" in lines,"release")
    hashes=[s.split()[3] for s in lines if s.startswith(("batch 106 decisions ","df8 106 decisions ",
                                                          "dfauto 106 decisions "))]
    check(hashes==["6b6c856ff9b4e2fc58c4f4904b852939e2b6535966ffbbf888e235ce71efc60c"]*3,"E70 regression")
    for w in (8,9):
        check(any(s.startswith(f"df width={w} cycles=") and "cycles=0 " not in s and
                  s.endswith(" variant=63") for s in lines),"fast path inactive")
    check("E53 PASS 25 of 25 decisions, seven invalid requests rejected" in record("verify"),"oracle")
    print("PASS E71–E75")


if __name__=="__main__":
    main()
