"""E208 review. Validate complete paired blocks before interpreting device counters."""
from pathlib import Path
from statistics import median
from math import isfinite
import sys

def require(ok):
    if not ok:raise ValueError("incomplete or inconsistent panel")

def parse(path):
    lines=Path(path).read_text().splitlines()
    require(lines[-1]=="Suite exit=0" and "Clean working tree" in lines and
            "PASS 48 paired requests with exact token identity" in lines)
    fixtures=[l for l in lines if l.startswith(("fixture ","bank ", "embedding ","binary "))]
    require(len(fixtures)==6)
    rows={}
    for line in lines:
        fields=line.split()
        if len(fields)!=14 or not fields[0].isdigit():continue
        i,r,c=map(int,fields[:3])
        row=list(map(float,fields[3:]))
        require((i,r,c) not in rows and all(map(isfinite,row)) and min(row)>=0
                and row[0]>=row[3]>row[2]>0 and abs(row[3]-row[2]-row[4])<1e-4)
        rows[i,r,c]=row
    require(set(rows)=={(i,r,c) for i in range(4) for r in (0,1,2,4) for c in range(3)})
    for k,channel in enumerate(("CPU Energy","GPU Energy","ANE0")):
        active=sum(v[8+k]>0 for v in rows.values())
        print(channel,"positive readings",active,"of 48", "unavailable" if not active else "device scope")
    return fixtures,rows

def main(paths):
    require(len(set(paths))==len(paths)>=2)
    panels=[parse(p) for p in paths]
    require(all(f==panels[0][0] for f,_ in panels))
    for c,k in enumerate((32,16,16)):
        for r in (0,1,2,4):
            pairs=[(rows[i,0,c],rows[i,r,c]) for _,rows in panels for i in range(4)]
            diff=[a[0]-b[0] for a,b in pairs]
            print("case",c,"route",r,"median wall ms",round(median(b[0] for _,b in pairs),2),
                  "decode tok/s",round(1000*(k-1)/median(b[4] for _,b in pairs),2),
                  "paired savings ms min median max",*[round(v,2) for v in (min(diff),median(diff),max(diff))],
                  "wins",sum(x>0 for x in diff),"of",len(pairs))

if __name__=="__main__":main(sys.argv[1:])
