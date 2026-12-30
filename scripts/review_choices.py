"""Replay E48 in strict mode and reject altered records before using summaries."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from qwen_quant import trace, single
from vm_choices import IMAGE, check, digest, panel, policy_cases, report, run


def audit(name,lines,live):
    check(single(lines,"choose ")=="choose "+digest(IMAGE),"image drift")
    cases=list(panel(name))
    by_policy={}
    for policy,cap in (("symbolic",0),("partial",14),("neural",128),("routed",None)):
        jobs=policy_cases(cases,cap)
        rows=[s.split(" ",1)[1].split(",") for s in lines if s.startswith(policy+" result,")]
        if cap is None:
            selected=[by_policy[job.allowance][i] for i,(job,_,_) in enumerate(jobs)]
            if name=="pilot":
                check(not rows,"pilot predates policy")
                rows=selected
            check(rows==selected,"routing drift")
        else:
            by_policy[cap]=rows
        buf=io.StringIO()
        with redirect_stdout(buf):
            report(name,policy,jobs,rows)
        summary=buf.getvalue().splitlines()
        if policy!="routed" or name!="pilot":
            check([s for s in lines if s.startswith(f"{name} {policy} style=")]==summary,"summary drift")
        if live:
            print(summary[-1])
        if live and cap is None:
            actual=run([job for job,_,_ in jobs])
            check(actual==rows,"native and source decisions differ")
    for weak,full in zip(by_policy[14],by_policy[128]):
        for i in range(8):
            if int(weak[6])&(1<<(i//4)):
                check(weak[-8+i]==full[-8+i],"changed active score")


if __name__=="__main__":
    check(os.environ.get("AIOS_VM_ARCHIVE")=="1","need strict VM")
    for name in ("pilot","challenge","ambiguity"):
        lines=trace(Path("results")/f"2026-12-23-vm-{name}.txt")
        audit(name,lines,True)
        for col in (2,5,8,9,-1):
            altered=lines.copy()
            pos=next(i for i,s in enumerate(lines) if s.startswith("neural result,"))
            fields=lines[pos].split(",")
            fields[col]="999999"
            altered[pos]=",".join(fields)
            try:
                audit(name,altered,False)
            except ValueError:
                continue
            raise ValueError("accepted changed result")
    print("E48 reviewed 224 retained decisions, 64 live routed requests, 15 mutations rejected")
