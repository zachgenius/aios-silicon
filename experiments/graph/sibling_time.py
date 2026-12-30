"""One warm worker at a time. Measure the entire GPU-ranked request."""
from pathlib import Path
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fork_client import ROOT,ask,process,check,digest
from sibling_check import panel,hashes
from sibling_review import order,ORDERS,review


if __name__=="__main__":
    prompts=panel()
    path=ROOT/"sibling_verified.json"
    proof=json.loads(path.read_text())
    check(proof["hashes"]==hashes(),"revalidate workers")
    print("panel",digest(path))
    rows=[]
    for r,modes in enumerate(ORDERS):
        for m in modes:
            with process(m+"_generate") as p:
                for i in [-1,*order(r)]:
                    j=max(0,i)
                    ids=prompts[j]
                    got,v,_=ask(p,ids,8,1)
                    check([list(x) for x in got]==proof["reference"][j]["values"],"outputs")
                    if i<0:continue
                    row=[r,m,i,len(ids),v]
                    print("sibling",json.dumps(row,separators=(",",":")))
                    rows.append(row)
    review(rows)
    print("PASS exact timed branch sets")
