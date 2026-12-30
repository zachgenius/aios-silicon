"""Measure whole requests in every engine order on frozen prompts."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from halt_check import pins,panel
from halt_review import MODES,BLOCKS,schedule,report
from fork_client import ROOT,process,ask,digest,check
from held_run import snapshot


if __name__=="__main__":
    cases=panel()
    path=ROOT/"halt_verified.json"
    check(pins()==json.loads(path.read_text()),"revalidate halt image")
    rev=int(os.getenv("HALT_REVERSE","0"))
    check(rev in (0,1),"order")
    print("verified",digest(path))
    print("reverse",rev)
    rows=[]
    for block in BLOCKS:
        print("before",snapshot())
        with ExitStack() as stack:
            workers={m:stack.enter_context(process(m+"_generate")) for m in MODES}
            def issue(i,m):
                x=cases[i]
                got,t,_=ask(workers[m],x["ids"],x["b"],x["k"],x["stop"])
                check([list(v) for v in got]==x["gold"],"output mismatch")
                return x["k"],[len(v[2]) for v in got],t
            for m in MODES:issue(block[0],m)
            for r,i,m in schedule(block,rev):
                row=[r,i,m,*issue(i,m)]
                print("sample",json.dumps(row,separators=(",",":")))
                rows.append(row)
            print("after",snapshot())
    report(rows,rev)
    print("PASS exact timed E402 outputs")
