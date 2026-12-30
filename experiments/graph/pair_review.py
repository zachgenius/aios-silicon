"""Audit two-sided command and stage coverage. Only measured rounds enter estimates."""
from statistics import mean,median
from pathlib import Path
import math
import sys

engines=("mixed","default","batch256")
modes=("stock","whole","full","sample")
rounds=range(8)


def require(value,what):
    if not value:
        raise ValueError(what)


def read(path,screen=False):
    rounds=range(2 if screen else 8)
    modes=("whole","full") if screen else ("stock","whole","full","sample")
    lines=Path(path).read_text().splitlines()
    require(lines[-1]=="Suite exit=0" and any(s.startswith("PASS matched") for s in lines),"failed run")
    require("fixture 7eee498a35906b5b240de7bd7b2472d9e7ba8ebbc23da058e1f8e4f6b8880db0" in lines,"fixture")
    require(len([x for x in lines if x.startswith("greedy ") and len(x.split())==33])==1,"output count")
    times={}
    stages={}
    workers={}
    order={i:[] for i in rounds}
    for s in lines:
        a=s.split()
        if not a:continue
        if a[0]=="worker":
            workers[tuple(a[1:3])]=a[3]
        if a[0]=="trial":
            j,e,m=int(a[1]),a[2],a[3]
            if j<0:continue
            t=list(map(float,a[4:]))
            require(len(t)==5 and min(t[:2])>0 and sum(t[:2])<t[2]+.2,"request time")
            times[e,m,j]=t
            order[j].append((e,m))
        if len(a)>2 and a[2]=="pair":
            e,m=a[:2]
            j,f,n=int(a[3])-1,int(a[4]),int(a[5])
            if j<0:continue
            require((e,m,j,f) not in stages and f in (0,1),"duplicate or wrong phase")
            counts=list(map(int,a[7::2]))
            v=list(map(float,a[8::2]))
            gpu=float(a[6])
            require(len(v)==len(counts)==5 and all(math.isfinite(x) and x>=0 for x in v),"durations")
            require(0<gpu and sum(v)<=gpu*1.02,"time conservation")
            if e=="mixed":
                require(n==(16,1)[f] and abs(gpu-times[e,m,j][3+f])<.01,"native commands")
            else:
                require(n==((32 if e=="default" else 64),124)[f],"external commands")
            if m=="whole":require(sum(counts)==sum(v)==0,"unexpected stages")
            else:
                require(min(counts[:4])>0 and (counts[4]>0)==(m=="sample" or f==1),"coverage")
                require(gpu*.90<sum(v),"insufficient counter span")
            stages[e,m,j,f]=(gpu,v,counts)
    keys={(e,m) for e in engines for m in modes}
    require(set(workers)==keys,"worker coverage")
    for e in engines:
        if screen:
            require(workers[e,"whole"]==workers[e,"full"],"screen identity")
            continue
        require(len({workers[e,m] for m in modes[1:]})==1,"instrument drift")
        require(workers[e,"stock"]!=workers[e,"full"],"stock identity")
    for j in rounds:
        require(set(order[j])==keys and len(order[j])==len(keys),"round")
        if j%2:require(order[j]==order[j-1][::-1],"unbalanced order")
    require(len(stages)==len(engines)*(2 if screen else 3)*len(rounds)*2,"coverage")
    for e in engines:
        for f in (0,1):
            for m in (modes if screen else modes[1:]):
                for j in rounds:
                    require(stages[e,m,j,f][0]<=times[e,m,j][f]+.2,"GPU exceeds request")
        if screen:continue
        for k in range(4):
            whole={stages[e,"full",j,0][2][k] for j in rounds}
            require(whole=={sum(stages[e,"sample",j,0][2][k] for j in rounds)},"prompt sweep coverage")
    return times,stages


def show(*x):
    print(*(round(v,3) if isinstance(v,float) else v for v in x))


def review(path):
    t,s=read(path)
    for f in (0,1):
        d=31 if f else 1
        print("decode ms per step" if f else "first ms")
        for e in engines:
            for m in modes:
                v=[t[e,m,j][f]/d for j in rounds]
                show(e,m,"median",median(v),"mean",mean(v),"range",min(v),max(v),
                     "median paired % from stock",100*median(t[e,m,j][f]/t[e,"stock",j][f]-1 for j in rounds))
        def gpu(e,j):
            return s[e,"whole",j,f][0]/d
        def ops(e,m,j):
            scale=1 if f or m=="full" else 8
            return [v*scale for v in s[e,m,j,f][1][:4]]
        print("stages P A C R (projection attention cache/copy remaining), means")
        for e in engines:
            show(e,"whole GPU",mean(gpu(e,j) for j in rounds),"outside",
                 mean(t[e,"whole",j][f]/d-gpu(e,j) for j in rounds))
            for m in ("full","sample"):
                show(e,m,*map(mean,zip(*(ops(e,m,j) for j in rounds))))
        for m in modes:
            change=[(t["batch256",m,j][f]-t["default",m,j][f])/d for j in rounds]
            remaining=[(t["mixed",m,j][f]-t["batch256",m,j][f])/d for j in rounds]
            show("256 vs 512",m,"mean",mean(change),"median",median(change),
                 "range",min(change),max(change),"positive",sum(v>0 for v in change),
                 "matched residual",mean(remaining),"median",median(remaining))
        for e in engines[1:]:
            def delta(fn):
                return [fn("mixed",j)-fn(e,j) for j in rounds]
            gaps=delta(lambda x,j:t[x,"stock",j][f]/d)
            g=mean(delta(gpu))
            h=mean(delta(lambda x,j:t[x,"whole",j][f]/d-gpu(x,j)))
            show("vs",e,"stock median",median(gaps),"mean",mean(gaps),"whole GPU",g,"outside",h)
            for m in ("full","sample"):
                if not f:
                    phase=mean(delta(lambda x,j:t[x,m,j][f]))
                    tracked=mean(delta(lambda x,j:s[x,m,j,f][0]))
                    show(m,"measured gap",phase,"tracked GPU",tracked,"outside",phase-tracked)
                diffs=[delta(lambda x,j:ops(x,m,j)[k]) for k in range(4)]
                means=list(map(mean,diffs))
                show(m,"delta",*means,"GPU remainder",g-sum(means),
                     "stock minus whole",mean(gaps)-g-h,"A+P / stock %",100*sum(means[:2])/mean(gaps) if abs(mean(gaps))>.001 else "undefined")
                if m=="full" and not f:
                    show("full between stages",tracked-sum(means))
                show(m,"positive pairs",*(sum(v>0 for v in x) for x in diffs))
    print("PASS paired order, worker identity, phase times, GPU bounds and sweep counts")


def review_screen(path):
    t,s=read(path,True)
    rows=[line.split() for line in Path(path).read_text().splitlines() if line.startswith("scores ")]
    require(len(rows)==6,"score coverage")
    for e in engines:
        pairs=[r for r in rows if r[1]==e]
        require([r[2] for r in pairs]==["stock","full"] and pairs[0][3:]==pairs[1][3:] and
                int(pairs[0][3])==(32 if e=="mixed" else 2),"logit drift")
    print("Screen only. Two trials. Decode categories cover one sampled step per request.")
    for f in (0,1):
        print("decode per step" if f else "first selection")
        scale=31 if f else 1
        data={}
        for e in engines:
            values=[]
            for j in range(2):
                base=t[e,"whole",j][f]/scale
                total=t[e,"full",j][f]/scale
                g=s[e,"whole",j,f][0]/scale
                gpu,v,_=s[e,"full",j,f]
                values.append([base,g,base-g,total,gpu/scale,*v[:4]])
            data[e]=list(map(mean,zip(*values)))
            show(e,"whole gpu outside full gpu P A C R",*data[e])
        for e in engines[1:]:
            delta=[x-y for x,y in zip(data["mixed"],data[e])]
            show("vs",e,"delta",*delta)
            if not f:
                show("full GPU gaps",delta[4]-sum(delta[5:]),"full outside",delta[3]-delta[4],
                     "whole minus full",delta[0]-delta[3])
    print("PASS screen identity, scores, phase coverage and order")


if __name__=="__main__":
    for path in sys.argv[1:]:
        if "pair_screen" in Path(path).read_text():review_screen(path)
        else:review(path)
