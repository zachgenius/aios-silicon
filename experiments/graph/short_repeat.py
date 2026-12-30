"""E390 repeat. Cross all three-worker permutations with both request orders."""
from itertools import permutations
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from short_bench import verify,trials,cases,report,check


def compare(keys,rows,label):
    orders=[(p,bool((i+flip)%2)) for flip in (0,1) for i,p in enumerate(permutations(keys))]
    check(len(set(orders))==12 and len(rows)%2==0,"balanced three-worker pairs")
    records=[]
    for i in range(0,len(rows),2):
        records.extend(trials(keys,rows[i:i+2],len(orders),True,orders))
    report(records,keys,lambda n:label)
    k=len(rows[0][2])
    for key in keys:
        step=[(s[k][key][0]-s[1][key][0])/(k-1) for _,_,s in records]
        check(min(step)>0,"nonpositive additional-token estimate")
        print("feedback",label,key,"ms",median(step),"tok/s",1000/median(step),
              "range",min(step),max(step))


if __name__=="__main__":
    verify()
    keys=("chain","narrow","default")
    panel=cases()
    compare(keys,[(name,ids,gold[:33]) for name,ids,gold in panel[6,59]],6)
    compare(keys,panel[32,33],32)
    compare(keys,panel["held"],"held")
    compare(keys,panel[6,59],"full6")
    print("PASS crossed worker and request orders, greedy IDs and schedule counts")
