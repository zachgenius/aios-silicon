"""E396. Matched control variation by route and output count."""
from itertools import permutations
from math import ceil
from pathlib import Path
from statistics import median
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_review import check,times
from prefix_review import GOLD

ORDERS=list(permutations(range(3)))


def schedule(r):
    # Keep all three workers active. Rotating the order between long
    # requests could keep the same worker idle for four full responses.
    for j in range(5):
        k=33 if j==(0 if r%2 else 4) else 1
        for a in range(12):
            i=(r+j+(a if j%2 else -a))%12
            yield k,i,list(ORDERS[r if k==33 else (r+i+j)%6])


def report(rows):
    check([(r,k,i,o) for r,k,i,o,_ in rows]==
          [(s,k,i,o) for s in range(6) for k,i,o in schedule(s)],"matching schedule")
    for _,_,_,_,vs in rows:
        check(len(vs)==3,"triple")
        for v in vs:times(v)
    for limit in (1,33):
        for width,indices in ((8,(0,1)),(16,(2,3,4)),(32,(5,))):
            group=[(r,*(v[o.index(m)][0] for m in range(3)))
                   for r,k,i,o,v in rows if k==limit and i%6 in indices]
            diff=[(r,200*p/(a+b)-100) for r,a,b,p in group]
            spread=sorted(200*abs(a-b)/(a+b) for _,a,b,p in group)[ceil(.75*len(group))-1]
            session=[median(t for r,t in diff if r==s) for s in range(6)]
            change=median(d for _,d in diff)
            by_copy=[median(100*(x[3]/x[j]-1) for x in group) for j in (1,2)]
            passed=max([change,*by_copy]) < -spread and max(session)<0
            print(limit,width,len(group),"wall medians",*[round(median(v),4) for v in list(zip(*group))[1:]],
                  "paired ms",round(median(p-(a+b)/2 for _,a,b,p in group),5),
                  "paired %",round(change,4),"noise %",round(spread,4),"vs copies",*[round(t,4) for t in by_copy],
                  "sessions",*[round(t,3) for t in session],"pass",passed)


if __name__=="__main__":
    check(len(sys.argv)>1,"supply trace")
    for path in sys.argv[1:]:
        lines=Path(path).read_text().splitlines()
        check("Clean working tree" in lines and lines[-1]=="Suite exit=0" and "prefix panel "+GOLD in lines,
              "source or prefix mismatch")
        check([s for s in lines if s.startswith("checked ")]==
              [f"checked {i} {m} requests 61 IDs 445" for i,m in enumerate(("base","base","paired"))]*6,
              "worker counts")
        report([json.loads(s[7:]) for s in lines if s.startswith("triple ")])
