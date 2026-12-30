"""Audit retained Qwen4 E60-E63 traces without loading the weights."""
from pathlib import Path
from statistics import median
import json
import re
from lab import check, summarize
from paired import summarize as summarize_pairs
from profile_report import profile


def trace(stage):
    path=Path("results")/f"2026-12-23-{stage}.txt"
    lines=path.read_text().splitlines()
    check(lines[-1]=="Suite exit=0" and "Clean working tree" in lines,"incomplete trace")
    source=next(x.split()[1] for x in lines if x.startswith("Source "))
    print(stage,source)
    return path,lines


def audit(stage,modes,rounds,count):
    _,lines=trace(stage)
    check(any(s.startswith(f"exact logits {modes} {count} ") for s in lines),"capture")
    rows=[]
    timing=None
    draft=None
    for line in lines:
        if line.startswith("E63 replay="):
            timing=list(map(float,re.findall(r"[0-9.]+",line[4:])))
        elif line.startswith("draft proposed="):
            draft=list(map(int,re.findall(r"[0-9]+",line)))
        elif line.startswith("sample "):
            row=json.loads(line[7:])
            m=row["mode"]
            lead=(row["prompt"]+row["trial"])%len(modes)
            check(m==modes[(lead+len(rows))%len(modes)],"leader")
            check(row["wall"]+.01>=row["first"]+row["decode"]>0,"timer")
            if stage.startswith("replay"):
                check(timing and timing[0]==int(m==37) and min(timing[1:])>0,"timing")
                row["encode"],row["gpu"]=timing[1:]
            if m in (13,21):
                check(draft and draft[-1]==len(row["ids"]),"proposal stats")
                row["draft"]=draft
            timing=draft=None
            rows.append(row)
    summarize(rows,modes,3,rounds)
    for m in modes:
        group=[r for r in rows if r["mode"]==m]
        if "encode" in group[0]:
            print(m,"median encode/gpu ms",*[round(median(r[k] for r in group),4) for k in ("encode","gpu")])
        if m in (13,21):
            print(m,"proposed/accepted/rejected groups/target calls/ids",
                  [sum(c) for c in zip(*(r["draft"] for r in group))])


def frozen():
    _,lines=trace("frozen")
    rows=[json.loads(s[5:]) for s in lines if s.startswith("pair ")]
    summarize_pairs(rows)
    for key in ("original","batch"):
        print(key,"decode/client",round(median(15000/r[key]["decode"] for r in rows),3),
              round(median(16000/r[key]["wall"] for r in rows),3))
    for metric in ("first","decode","wall"):
        ratios=[r["original"][metric]/r["batch"][metric] for r in rows]
        print(metric,"median ratio",round(median(ratios),4),"wins",sum(r>1 for r in ratios))


if __name__=="__main__":
    for name in ("operators","operators-selected"):
        profile(trace(name)[0])
    _,oracle=trace("operator-verify")
    check(any("E53 PASS 25 of 25" in s for s in oracle),"oracle")
    _,eos=trace("replay-eos")
    check(any("E63 PASS both forced EOS" in s for s in eos),"early stop")
    check(sum(s.strip()=="Paris. The capital of Germany" for s in eos)==2,"raw decode")
    audit("kernels",[0,1,2,4,7],5,34)
    audit("kernel-holdout",[0,5,7],3,36)
    for name in ("neural","neural-repeat"):
        audit(name,[5,13,21],3,122)
    audit("replay",[5,37],4,113)
    frozen()
    _,lines=trace("release-check")
    digests=[s.split()[3] for s in lines if " 105 decisions " in s]
    check(len(digests)==5 and len(set(digests))==1 and "All captured logits identical" in lines,"shipping binaries")
    print("E60-E63 audit PASS")
