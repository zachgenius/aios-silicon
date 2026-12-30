"""Check the stored E306–308 comparisons without starting model workers."""
import math
from pathlib import Path
from statistics import mean,median
import sys


def require(value,msg):
    if not value:raise ValueError(msg)


def show(*items):
    print(*(round(x,4) if isinstance(x,float) else x for x in items))


def read(path):
    lines=Path(path).read_text().splitlines()
    require(lines[-1]=="Suite exit=0","unsuccessful trace")
    return [s.split() for s in lines if s]


def panel(path,n,expected):
    rows=read(path)
    measured=range(n)
    workers=("base","wide","llama","am","lm")
    identity={p[1]:p[2] for p in rows if p[0]=="worker"}
    require(set(identity)==set(workers) and len(set(identity.values()))==5,"worker identity")
    require([p[1:] for p in rows if p[0]=="fixture"]==[
        ["7eee498a35906b5b240de7bd7b2472d9e7ba8ebbc23da058e1f8e4f6b8880db0","rounds",str(n)]],"fixture")
    history=[p[1:] for p in rows if p[0]=="greedy"]
    require(len(history)==1 and len(history[0])==32 and any(p[:3]==["PASS","matched","histories,"] for p in rows),"greedy")
    for name,key in (("base","mixed"),("wide","wide")):
        stamps=[p[2:] for p in rows if p[:2]==["image",key]]
        require(len(stamps)==1 and stamps[0][:2]==expected[name] and stamps[0][0]==identity[name],"image")
    if n==8:
        for e,k in (("mixed",32),("default",2)):
            signatures=[p[2:] for p in rows if p[:2]==["logits",e]]
            require(len(signatures)==2 and [x[0] for x in signatures]==["stock","feedback"]
                    and signatures[0][1:]==signatures[1][1:] and int(signatures[0][1])==k,"meter scores")
    trial={}
    gpu={}
    attention={}
    state={}
    residency={}
    order={j:[] for j in measured}
    for p in rows:
        if p[0] not in ("trial","profile","operating","residency"):continue
        j,name=int(p[1]),p[2]
        if j<0:continue
        key=(name,j)
        if p[0]=="trial":
            first,dt,wall,fg,dg=map(float,p[3:8])
            require(key not in trial and 0<first<1550 and 0<dt<410 and first+dt<=wall+.2 and math.isfinite(wall),"bounds")
            if name in ("llama","lm"):require(fg==dg==-1,"missing external times")
            else:require(0<fg<=first+.2 and 0<dg<=dt+.2,"interval")
            trial[key]=[first,dt,wall,fg,dg]
            order[j].append(name)
        elif p[0]=="profile":
            f,commands=int(p[3]),int(p[4])
            ms=float(p[5])
            counts=list(map(int,p[6::2]))
            groups=list(map(float,p[7::2]))
            require(name in ("am","lm") and (key,f) not in gpu and f in (0,1),"phase coverage")
            require(commands==((16,1) if name=="am" else (32,124))[f],"submission count")
            require(0<ms<=trial[key][f]+.2 and len(counts)==5 and len(groups)==5 and
                    all(0<=x<=ms*1.02 for x in groups),"GPU times")
            if name=="am":require(abs(ms-trial[key][3+f])<.01,"internal GPU agreement")
            if f:
                require(counts[1]==28 and counts[3]>0 and sum(counts)==28+counts[3]
                        and .9*ms<=sum(groups)<=1.02*ms and 0<groups[1]<8,"attention coverage")
                attention[key]=groups[1]
            else:require(sum(counts)==sum(groups)==0,"split prompt")
            gpu[key,f]=ms
        elif p[0]=="residency":
            position=(key,p[3])
            fractions={int(v.split("=")[0]):float(v.split("=")[1]) for v in p[6:]}
            require(position not in residency and p[3] in ("first","decode") and
                    abs(sum(fractions.values())+float(p[5])-100)<.01,"device interval")
            residency[position]=fractions.get(3,0)
        else:
            require(key not in state and .98<=float(p[5])<=1 and 0<float(p[3])<=trial[key][2]+2,"operating interval")
            shares={int(x.split("=")[0]):float(x.split("=")[1]) for x in p[6:]}
            require(abs(sum(shares.values())-100*float(p[5]))<.05,"state shares")
            state[key]=shares
    require(len(trial)==5*n and len(gpu)==4*n and len(attention)==2*n,"missing data")
    for j in measured:
        require(set(order[j])==set(workers),"round")
        if j%2:require(order[j]==order[j-1][::-1],"order")
    show("rounds",n,"mean first decode wall ms, mean decode tok/s")
    for name in workers:
        t=[trial[name,j] for j in measured]
        show(name,*[mean(x[i] for x in t) for i in range(3)],mean(31000/x[1] for x in t))
    for a,b in (("base","wide"),("base","llama"),("wide","llama")):
        for f,phase in enumerate(("first","decode","wall","firstGPU","decodeGPU")):
            if f>2 and b=="llama":continue
            delta=[trial[a,j][f]-trial[b,j][f] for j in measured]
            show(a,"minus",b,phase,"mean",mean(delta),"median",median(delta),
                 "range",min(delta),max(delta),"positive",sum(x>0 for x in delta))
    for p,q in (("am","base"),("lm","llama")):
        show(p,"median paired decode overhead %",100*median(trial[p,j][1]/trial[q,j][1]-1 for j in measured),
             "attention mean",mean(attention[p,j] for j in measured))
    delta=[attention["am",j]-attention["lm",j] for j in measured]
    extra=mean(trial["base",j][1]-trial["llama",j][1] for j in measured)/31
    tracked=mean(gpu[("am",j),1]-gpu[("lm",j),1] for j in measured)/31
    show("per step original gap",extra,"profiled GPU gap",tracked,
         "sampled attention delta mean",mean(delta),"median",median(delta),
         "range",min(delta),max(delta),"positive",sum(x>0 for x in delta))
    if n==4:
        require(set(state)==set(trial) and len(residency)==2*len(trial),"missing state")
        alignment=[float(p[-1]) for p in rows if p[:2]==["end","alignment"]]
        require(len(alignment)==1 and 0<=alignment[0]<2,"endpoint drift")
        show("state 3 mean % of client interval, first and decode")
        for name in workers:
            show(name,*(mean(residency[(name,j),f] for j in measured) for f in ("first","decode")))
        for name in workers:
            show(name,"mean active % by device state",
                 {k:round(mean(state[name,j].get(k,0) for j in measured),3)
                  for k in sorted({k for r in state.values() for k in r})})
    return identity,history


def main(prefix):
    check=read(prefix+"e306-check.txt")
    expected={key:p[2:4] for p in check if p[0]=="image"
              for key in ["base" if p[1]=="mixed" else "wide"]}
    require(expected["base"][1]==expected["wide"][1],"weights")
    require(len([p for p in check if p[0]=="exact"])==2 and
            any(p[0]=="exact" and p[1]=="[4096]" and p[-2]=="946634752" for p in check),"KV")
    require(panel(prefix+"e307-time.txt",8,expected)==panel(prefix+"e308-states.txt",4,expected),"cross-panel identity")
    control=read(prefix+"e308-switch.txt")
    data={(int(p[1]),int(p[2])):list(map(float,p[3:])) for p in control if p[0]=="switch_trial"}
    require([int(p[2]) for p in control if p[0]=="switch_trial" and int(p[1])>=0]==[256,512,512,256]*4,"switch order")
    for i,k in enumerate(("first","decode","wall","firstGPU","decodeGPU")):
        values=[data[j,256][i]-data[j,512][i] for j in range(8)]
        record=[p for p in control if p[0]==k]
        require(len(record)==1 and abs(float(record[0][3])-mean(values))<=.0001
                and abs(float(record[0][5])-median(values))<=.0001
                and int(record[0][7])==sum(v>0 for v in values),"switch summary")
        show("switch",k,mean(values),median(values),sum(v>0 for v in values))
    print("PASS images, orders, durations, score checks, attention sampling and operating-state coverage")


if __name__=="__main__":main(sys.argv[1] if len(sys.argv)>1 else "results/2026-12-25-")
