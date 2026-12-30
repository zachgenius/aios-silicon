from pathlib import Path
from statistics import median
from collections import defaultdict
import sys

def profile(path):
    records=defaultdict(list)
    for l in Path(path).read_text().splitlines():
        if not l.startswith("meter "):continue
        _,rnd,mode,pos,width,count,gpu,total,span,union,*ops=l.split()
        v=dict(gpu=float(gpu),total=float(total),span=float(span),union=float(union))
        d={}
        for op in ops:
            name,x=op.split("=")
            raw,split=map(float,x.split("/"))
            d[name]=split
        assert abs(sum(d.values())-v["union"])<.1
        assert int(mode)!=2 or int(count)==1283
        records[int(width),int(mode)].append((v,d))
    for k,rows in sorted(records.items()):
        assert len(rows)==(9 if k[0]==1 else 3)
        print(k, {n:round(median(r[n] for r,_ in rows),2) for n in rows[0][0]})
        if k[1]:
            pc={n:median(d.get(n,0)/v["union"]*100 for v,d in rows) for n in rows[0][1]}
            print("share %",[(n,round(v,1)) for n,v in sorted(pc.items(),key=lambda item:-item[1])[:14]])
    assert len(records)==6
if __name__=="__main__":
    profile(sys.argv[1])
