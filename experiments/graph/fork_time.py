"""E398. Give the serial control the selected IDs for free. Include every prompt."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fork_review import ORDERS,SHAPES,schedule,review
from fork_client import ROOT,process,ask,check
from rank_check import cases,pins
from match35_check import ask as replay


def measure(p,key,x):
    ids,choices,k,expected=(x[i] for i in ("prefix","choices","k","expected"))
    if key=="generate":
        times=[]
        for root,gold in zip(choices,expected,strict=True):
            got,stats=replay({"compact":p},"compact",("fresh",ids+[root],gold))
            check(got==gold,"fresh IDs")
            times.append(stats[:3])
        return list(map(sum,zip(*times)))
    auto=key=="rank_generate"
    output,times,_=ask(p,ids,len(choices) if auto else choices,k)
    if auto:
        check([a[0] for a in output]==choices,"GPU selection")
    check([a[-1] for a in output]==expected,"sibling IDs")
    return times


if __name__=="__main__":
    panel=cases()
    hashes=pins()
    check(hashes==json.loads((ROOT/"rank_verified.json").read_text()),"E398 drift")
    print("pins",hashes)
    rows=[]
    for r,order in enumerate(ORDERS):
        for key in order:
            with process(key) as p:
                measure(p,key,panel[0])
                for i in schedule(r):
                    x=panel[i]
                    shape=[len(x["prefix"]),len(x["choices"]),x["k"]]
                    check(tuple(shape)==SHAPES[i%6],"shape")
                    row=[r,key,i,shape,measure(p,key,x)]
                    rows.append(row)
                    print("branches",json.dumps(row,separators=(",",":")))
    review(rows)
    print("PASS all roots and continuation IDs matched the verified panel")
