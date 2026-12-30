"""E171. Verify coverage, order balance, clocks, independent selection and paired differences."""
from collections import Counter
from math import isfinite
from statistics import median
from review_matrix import trace,check


def one(lines,prefix):
    value,=[s[len(prefix):] for s in lines if s.startswith(prefix)]
    return value


def read(lines,names,k,reps):
    trials=[s.split() for s in lines if s.startswith("trial ")]
    check(len(trials)==4*(reps+1),"trial count")
    values={name:[] for name in names}
    pos=Counter()
    edge=Counter()
    for j in range(-1,reps):
        order=[]
        for tag,rep,name,a,b,g,match,count in trials[(j+1)*4:(j+2)*4]:
            check(int(rep)==j and match=="matched" and int(count)==k,"IDs")
            order.append(name)
            a,b,g=map(float,(a,b,g))
            check(0<a<=b and isfinite(b) and (k==1 or b>a),"time")
            check((g==0 if name in ("batch256","default") else 0<g<=a),"GPU")
            if j>=0:values[name].append((a,b,g,b-a))
        check(set(order)==set(names),"paths")
        if j>=0:
            pos.update(enumerate(order))
            edge.update(zip(order,order[1:]))
    check(len(pos)==16 and len(edge)==12 and set(pos.values())==set(edge.values())=={reps//4},"orders")
    for name,samples in values.items():
        if name.isdigit():
            check(f"coverage {name} {reps+1} 433" in lines,"fused coverage")
        print(k,name,"first, total, GPU prefill, decode ms",*(round(median(x),4) for x in zip(*samples)),
              "decode t/s",round(median(63000/x[3] for x in samples),4) if k==64 else "-")
    return values


def main():
    verified=trace("attn-verify")
    screen=trace("attn-screen")
    bench=trace("attn-bench")
    control=trace("gap-time")
    build=trace("attn-build")
    check(one(build,"directSplit8x16 bytes ").split()[-1]==one(verified,"directSplit8x16.archive "),"archive")
    for lines in (screen,bench):
        check(one(lines,"fused ")==one(verified,"window "),"binary")
        for name in ("directSplit8x16","onlineMerge"):
            prefix=name+".archive "
            check(one(lines,prefix)==one(verified,prefix),"kernel")
        check(one(lines,"BF16 ").split(" external ")[0]==one(control,"BF16 ").split(" external ")[0],"control")
    check(one(bench,"panel 4096 64 payload ")==one(control,"request 4096 64 "),"workload")
    check(one(bench,"reference ").replace(" ","")==one(control,"tokens 4096 aios "),"IDs")
    for name in ("default","batch256"):
        check("observer False FA kernels True" in one(bench,name+" 29/29 f16 "),"placement")
    options=["256","512","1024"]
    times=read(screen,["aios",*options],1,4)
    winner=min(options,key=lambda key:median(x[0] for x in times[key]))
    check(one(screen,"selected by median first ")==winner,"selection")
    print("independent winner",winner)
    values=read(bench,["aios",winner,"default","batch256"],64,8)
    for key in ("aios","default","batch256"):
        pairs=list(zip(values[key],values[winner],strict=True))
        for i,label in enumerate(("first","total","gpu","decode")):
            if i==2 and key!="aios":continue
            gap=[a[i]-b[i] for a,b in pairs]
            ratios=[a[i]/b[i] for a,b in pairs]
            print(key,label,"minus fused ms",round(median(gap),3),"ratio",round(median(ratios),5),
                  "fused wins",sum(d>0 for d in gap),"range",round(min(gap),3),round(max(gap),3))
    print("PASS image identity, all 64 outputs, 48 measured + 8 warm, balanced position and predecessor")


if __name__=="__main__":
    main()
