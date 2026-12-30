"""Recompute E146 panel results from checked-in rows without a GPU or ML environment."""
from collections import Counter
from pathlib import Path
from statistics import median
import math


def require(ok):
    if not ok:
        raise ValueError("inconsistent timing trace")


def review(name,suffix,pairs):
    matches=list(Path("results").glob("*-isa-resident-"+suffix+".txt"))
    require(len(matches)==1)
    lines=matches[0].read_text().splitlines()
    require("Clean working tree" in lines and lines[-1]=="Suite exit=0")
    require(any(x.startswith("PASS "+name+" ") and "A/B/A" in x for x in lines))
    start=[i for i,line in enumerate(lines) if line.startswith("panel ")]
    require(len(start)==len(pairs))
    for pos,pair in zip(start,pairs,strict=True):
        require(lines[pos].split()[1:3]==[name,pair])
        rows=[line.split() for line in lines[pos+1:pos+57]]
        balance=Counter()
        ratios=[]
        for j in range(28):
            a,b=rows[2*j:2*j+2]
            require(a[:2]==b[:2]==[str(j-4),str(j%2)] and {a[2],b[2]}==set(pair))
            for row in (a,b):
                require(len(row)==8 and all(0<float(x)<60000 for x in row[3:5]))
                expected={"R":(41,118,41),"M":(41,149,36),"E":(41,174,21),"F":(41,220,1)}
                require(tuple(map(int,row[5:]))==(expected[row[2]] if name=="encoder" else (1,6,1)))
            if j>=4:
                balance[a[1],a[2]]+=1
                t={row[2]:float(row[3]) for row in (a,b)}
                ratios.append(t[pair[0]]/t[pair[1]])
        require(len(balance)==4 and set(balance.values())=={6})
        times=[]
        for i,c in enumerate(pair):
            observed=[float(row[3]) for row in rows[8:] if row[2]==c]
            times.append(median(observed))
            require(math.isclose(times[-1],float(lines[pos+57+i].split()[5])))
        wins=sum(t>1 for t in ratios)
        r=lines[pos+59].split()
        require(math.isclose(median(ratios),float(r[5])) and int(r[7])==wins)
        require(lines[pos+60].startswith("PASS "+pair+" 56 timed requests"))
        print(name,pair,"median ms",*times,"paired ratio",median(ratios),"wins",wins)
    return next(line for line in lines if line.startswith("Source "))


if __name__=="__main__":
    a=review("encoder","encoder",["RM","RE","RF"])
    b=review("projection","query",["RF"])
    require(a==b)
    print("PASS shared revision, order balance, 224 executions, 96 measured pairs")
