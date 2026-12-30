"""E401. Measure launches, resizing and same-shape feedback separately."""
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from depth_check import inputs,pins
from lean_check import proof
from lean_review import schedule,review,SIZES
from fork_client import ROOT,process,ask,digest,check
from held_run import snapshot


if __name__=="__main__":
    inputs()
    check(pins()==json.loads((ROOT/"depth_verified.json").read_text())["pins"],"E400 drift")
    path=ROOT/"lean_verified.json"
    panel=json.loads(path.read_text())
    check(proof()==panel["pins"],"E401 drift")
    print("panel",digest(path))
    if "scratch=131072," in (ROOT/"lean.inc").read_text():print("direct state")
    reverse=int(os.getenv("LEAN_REVERSE","0"))
    check(reverse in (0,1),"order")
    print("reverse",reverse)
    rows=[]
    for r in range(4):
        print("before",snapshot())
        with ExitStack() as stack:
            workers={}
            for record in schedule(r,reverse):
                _,g,phase,i,m=record
                item=panel["cases"][i]
                b,k=item["b"],item["k"]
                check((b,k)==SIZES[g],"shape")
                if phase=="launch":
                    start=perf_counter_ns()
                    workers[m]=stack.enter_context(process(m+"_generate"))
                out,t,_=ask(workers[m],item["ids"],b,k)
                if phase=="launch":t[0]=(perf_counter_ns()-start)/1e6
                check([list(x) for x in out]==item["gold"],"changed answer")
                row=record+[t]
                print("trial",json.dumps(row,separators=(",",":")))
                rows.append(row)
            print("after",snapshot())
    review(rows,reverse)
    print("PASS exact E401 timed outputs")
