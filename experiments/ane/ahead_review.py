"""Offline E195 review. Reject incomplete or mispaired rows and recount dense work."""
import math
import os
from pathlib import Path
import re
from statistics import median
import sys


def check(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    lines=Path(path).read_text().splitlines()
    check("Clean working tree" in lines and lines[-1]=="Suite exit=0","unfinished trace")
    return lines


def panel(lines,candidate=None):
    control=[0,4,-15,8,15]
    orders=[control]+[control[i:]+control[:i] for i in [2,4,1,3,0]]
    if candidate:
        orders=[[0,candidate]]+[[candidate,0],[0,candidate]]*3
    keys=[(j,r) for j,order in enumerate(orders,-1) for r in order]
    trials=[s.split() for s in lines if s.startswith("trial ")]
    event=[s.split() for s in lines if s.startswith("execution ")]
    check(len(keys)==len(trials)==len(event),"length")
    results={}
    for i,((j,r),trial,rec) in enumerate(zip(keys,trials,event,strict=True)):
        check(list(map(int,trial[1:3]))==[j,r] and trial[7:]==["matched","64"],"order or feedback")
        check(list(map(int,rec[1:4]))==[i,r,abs(r)],"offload")
        first,total,gpu,whole=map(float,trial[3:7])
        host,evaluate,overlap=map(float,rec[4:])
        check(0<gpu<=first<total and gpu<whole<=total and math.isfinite(total),"trial")
        check(0<=overlap<=evaluate<=host<=first and (host>0)==(r!=0),"execution")
        check((r>0)==(overlap>0),"overlap")
        if j>=0:results.setdefault(r,[]).append((first,total,gpu,host,evaluate,overlap))
    for r,rows in sorted(results.items()):
        sums=list(map(sum,zip(*rows)))
        print("tiles",r,"median first total GPU-first host eval overlap ms",
              *(round(median(col),4) for col in zip(*rows)),
              "overlap fraction",round(sums[5]/sums[4],5) if r else "-")
        for k in (0,1):
            d=[base[k]-v[k] for base,v in zip(results[0],rows,strict=True)]
            print(("first","total")[k],"paired ms",*[round(t,3) for t in d],
                  "median",round(median(d),3),"wins",sum(t>0 for t in d))
    best=min((r for r in results if r>0),key=lambda r:median(row[0] for row in results[r]))
    check("candidate "+str(best) in lines,"selection")
    if candidate:
        # A small effect must survive both directions of the paired order.
        wins=[]
        for k in (0,1):
            d=[base[k]-v[k] for base,v in zip(results[0],results[best],strict=True)]
            wins.append(all(median(part)>0 for part in (d,d[::2],d[1::2])))
        print("confirmation by order, first and total",*wins,"both pass",all(wins))
    return best


def work():
    base=Path(Path("build/isa/joined").read_text().strip())
    code=(base/"straight.inc").read_text().split("void tile(bool select){")[1]
    prefix,last=code.split("if(!select)return;")
    def macs(s):
        a=re.findall(r"product<projectionLayout\[\d+\]>\((\d+),(\d+),",s)
        return len(a),sum(int(m)*int(k)*256 for m,k in a)
    n,m=macs(prefix)
    u,v=macs(last)
    check(n*16+u==3076 and prefix.count("projectionLayout[10]")==1,"schedule")
    total=m*16+v
    print("tiled projection dispatches",n*16+u,"MACs",total)
    h=2048
    if os.environ.get("AIOS_FANOUT")=="1":
        root=Path(Path("build/isa/fanout").read_text().strip())
        plan=(root/"fanout.inc").read_text()
        h=int(re.search(r",H=(\d+),",plan)[1])
        from hashlib import sha256
        image=sha256((root/"window").read_bytes()).hexdigest()
        check(any(s.startswith("images ") and s.endswith(image) for s in read(sys.argv[1])),"group identity")
        print("group channels",h)
    for r in (4,8,15):
        count=h*1024*256*r
        print("tiles",r,"MACs",count,"percent of tiled projection MACs",round(count*100/total,5))


def main():
    scores,screen,confirm=map(read,sys.argv[1:])
    for key,group in (("images ",(scores,screen,confirm)),("4k+64 ",(screen,confirm))):
        values=[[s for s in g if s.startswith(key)] for g in group]
        check(len(values[0])==1 and all(v==values[0] for v in values),"identity")
    checks=[s.split() for s in scores if s.startswith("accuracy ")]
    check([int(c[1]) for c in checks]==[0,4,8,15,-15],"routes")
    for c in checks:
        check(0<=float(c[3])<1e-4 and 0<=float(c[5])<1e-4 and c[-5:]==["ids","64","74","eligible","1"],"accuracy")
    print("calibration")
    choice=panel(screen)
    print("held-out timing, same prompt",choice)
    panel(confirm,choice)
    work()
    print("PASS evidence checks")


if __name__=="__main__":
    main()
