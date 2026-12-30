"""Run all six orders per prompt with three workers kept active."""
from contextlib import ExitStack
from pathlib import Path
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fork_client import ROOT,ask,process,check,digest
from held_run import snapshot
from sibling_check import panel,hashes
from sibling_review import order,ORDERS,MODES,review


if __name__=="__main__":
    prompts=panel()
    path=ROOT/"sibling_verified.json"
    proof=json.loads(path.read_text())
    check(proof["hashes"]==hashes(),"revalidate workers")
    print("panel",digest(path))
    print("schedule adjacent")
    rows=[]
    for start in (0,3):
        print("before",snapshot())
        with ExitStack() as stack:
            workers={m:stack.enter_context(process(m+"_generate")) for m in MODES}
            def issue(mode,i):
                got,v,_=ask(workers[mode],prompts[i],8,1)
                check([list(x) for x in got]==proof["reference"][i]["values"],"outputs")
                return v
            for m in MODES:issue(m,0)
            for r in range(start,start+3):
                for i in order(r):
                    for m in ORDERS[(r+i)%6]:
                        row=[r,m,i,len(prompts[i]),issue(m,i)]
                        print("sibling",json.dumps(row,separators=(",",":")))
                        rows.append(row)
            print("after",snapshot())
    review(rows,True)
    print("PASS exact timed branch sets")
