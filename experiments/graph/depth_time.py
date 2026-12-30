"""Adjacent comparisons with both orders per prompt and a one-step control."""
from contextlib import ExitStack
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from depth_check import inputs,pins
from depth_review import GROUPS,schedule,review
from fork_client import ROOT,process,ask,digest,check
from held_run import snapshot


if __name__=="__main__":
    data=inputs()
    path=ROOT/"depth_verified.json"
    proof=json.loads(path.read_text())
    check(pins()==proof["pins"],"E400 drift")
    print("panel",digest(path))
    rows=[]
    for modes in GROUPS:
        print("before",snapshot())
        with ExitStack() as stack:
            workers={m:stack.enter_context(process(m+"_generate")) for m in modes}
            def measure(i,m):
                ids,b,k=data[i]
                out,t,_=ask(workers[m],ids,b,k)
                check([list(x) for x in out]==proof["reference"][i],"changed output")
                return [len(ids),b,k],t
            for m in modes:measure(0 if len(modes)==2 else 3,m)
            for r,i,m in schedule(modes):
                row=[r,i,m,*measure(i,m)]
                rows.append(row)
                print("depth",json.dumps(row,separators=(",",":")))
            print("after",snapshot())
    review(rows)
    print("PASS exact timed depth outputs")
