"""E178. Recompute projection rates and matching controls from archived runs."""
import ast
from collections import Counter,defaultdict
from math import isclose,isfinite
from statistics import median
from review_attention import trace,one,check


def audit_programs(lines):
    records={}
    tags={"fp32":0x44,"copy":0x44,"bf16":0x40,"fp16":0x42}
    for key,tag in tags.items():
        setup,main=one(lines,key+" setup 128 ").split(" main 1532 ")
        if key=="fp32":control=(setup,main)
        check(setup==control[0] and (main==control[1])==(key in ("fp32","copy")),"program")
        rows=ast.literal_eval(one(lines,key+" matrix candidates "))
        check([i for i,data in rows]==list(range(700,892,12)),"matrix positions")
        body=[bytes.fromhex(data) for i,data in rows]
        check(all(len(b)==12 and b[8]&127==tag for b in body),"matrix tags")
        records[key]=body
        size=4 if key in ("fp32","copy") else 2
        print(key,"logical matrix bytes per lane",32*4+8*size+8*2,"tag",hex(tag))
    check(records["fp32"]==records["copy"],"control")
    for x,y in zip(records["bf16"],records["fp16"],strict=True):
        check([a^b for a,b in zip(x,y)]==[0]*8+[2,0,0,0],"narrow arithmetic")


def audit_shapes(build,lines):
    runs=defaultdict(list)
    weights={}
    stream=[]
    checks={}
    names=("fp32","copy","bf16","fp16")
    for name in names:
        check(one(lines,"pipeline "+name+" ")=="lanes=32 maxThreads=1024 staticShared=0","resources")
    for s in lines:
        if s.startswith("stream "):
            _,j,ms,gb=s.split()
            check(int(j)==len(stream) and isclose((256<<20)/1e6/float(ms),float(gb),rel_tol=1e-7),"copy")
            stream.append(float(gb))
        if s.startswith("shape "):
            m,k,n,off=map(int,s.split()[1:])
            check("m,k,calls,offset "+s[6:] in build and (m,k) not in weights,"schedule")
            weights[m,k]=n
        if s.startswith("verify "):
            _,m,k,name,phase,_,err,_,delta=s.split()
            key=(int(m),int(k),name,int(phase))
            check(key not in checks and 0<=float(err)<1e-4 and isfinite(float(delta)),"scalar")
            checks[key]=float(err),float(delta)
        if s.startswith("sample "):
            _,m,k,j,p,t,ms=s.split()
            row=runs[int(m),int(k),int(j),int(p)]
            check(t in names and isfinite(float(ms)) and float(ms)>0,"timing")
            row.append((t,float(ms)))
    check(len(stream)==9 and len(weights)==5 and sum(weights.values())==3076,"coverage")
    check(len(runs)==120 and len(checks)==40,"sample count")
    bw=median(stream)
    print("copy GB/s",bw,"max sampled relative L2",max(x for x,y in checks.values()))
    total=Counter()
    for (m,k),n in weights.items():
        for name in names:
            for phase in (0,2):check((m,k,name,phase) in checks,"reference")
            check((checks[m,k,name,0][1]==0)==(name in names[:2]),"precision")
        ops=512*m*k
        for phase in range(3):
            pos=Counter()
            edges=Counter()
            series=defaultdict(list)
            for j in range(8):
                row=runs[m,k,j,phase]
                order=[t for t,ms in row]
                check(sorted(order)==sorted(names),"trial")
                pos.update(enumerate(order))
                edges.update(zip(order,order[1:]))
                for t,ms in row:series[t].append(ms)
            check(len(pos)==16 and len(edges)==12 and set(pos.values())==set(edges.values())=={2},"order")
            rates=[]
            for t in names:
                ms=median(series[t])
                total[phase,t]+=n*ms
                rates.append(round(ops/ms/1e9,3))
            print(m,k,"phase",phase,"TFLOP/s",*rates)
            if phase==1:
                traffic=256*k*4+2*m*k+256*m*4
                print("FP32 logical GB/s",round(traffic/median(series["fp32"])/1e6,2),
                      "stream extrapolation TFLOP/s",round(ops/traffic*bw/1e3,2))
    for p in range(3):
        print("weighted ms",p,*[round(total[p,t],3) for t in names])
    print("names",*names,"phases pack+product / product / repeated inputs")


def audit_decoder(verify,pair,bench):
    host=one(pair,"selected paired slice 512 host ")
    check(host==one(bench,"fused ")==one(trace("attn-verify"),"window ") and
          one(verify,"lengths ").endswith(host),"host")
    rows=[s for s in verify if s.startswith("request ")]
    check(len(rows)==5 and rows[0]==rows[1]==rows[2] and pair.count(rows[0])==2,"control rows")
    for name in ("fp32","copy","bf16","fp16"):
        outcome=one(verify,name+" aligned ")
        aligned=int(outcome.split()[0])
        worst=float(outcome.split(" max ")[1].split()[0])
        accept="mismatches []" in outcome and aligned==52 and worst<1e-4
        check(accept==outcome.endswith(" ACCEPT") and accept==(name in ("fp32","copy")),"scores")
        print(name,outcome)
    check(one(pair,"exact stock ").split()[1]==one(pair,"exact paired ").split()[1],"64 rows")
    check(one(pair,"exact paired ").split()[0]==one(pair,"squareFragments "),"layout")
    prior=trace("attn-bench")
    for prefix in ("panel 4096 64 payload ","reference ","BF16 ","directSplit8x16.archive ","onlineMerge.archive "):
        check(one(bench,prefix)==one(prior,prefix),"rerun identity")
    check(one(bench,"reference ")==one(pair,"IDs ") and
          "request "+one(bench,"panel 4096 64 payload ") in pair,"workload")
    trials=[s.split() for s in pair if s.startswith("trial ")]
    check(len(trials)==18,"pairs")
    gaps=[]
    for j in range(-1,8):
        replies={}
        for _,rep,name,a,b,g in trials[2*j+2:2*j+4]:
            a,b,g=map(float,(a,b,g))
            check(int(rep)==j and 0<g<=a<b and isfinite(b),"paired clocks")
            replies[name]=(a,b,g)
        check(list(replies)==["stock","paired"][::1 if j%2==0 else -1],"order")
        if j>=0:gaps.append([x-y for x,y in zip(replies["stock"],replies["paired"])])
    for label,delta in zip(("first","total","gpu"),zip(*gaps)):
        check(isclose(median(delta),float(one(pair,label+" paired saved ms ").split()[0])),"delta")
        print(label,"layout savings",median(delta),"wins",sum(x>0 for x in delta),
              "by order",median(delta[::2]),median(delta[1::2]))
    from review_attention import read
    for name in ("default","batch256"):
        check("observer False FA kernels True" in one(bench,name+" 29/29 f16 "),"placement")
    data=read(bench,["aios","512","default","batch256"],64,8)
    for key in ("aios","default","batch256"):
        pairs=list(zip(data["512"],data[key],strict=True))
        for i,label in ((0,"first"),(1,"total"),(3,"decode")):
            delta=[a[i]-b[i] for a,b in pairs]
            print("fused minus",key,label,"ms",round(median(delta),3),
                  "ratio",round(median(a[i]/b[i] for a,b in pairs),5),"fused wins",sum(x<0 for x in delta))


def main():
    build,shapes,verify,pair,bench=[trace("precision-"+name) for name in ("build","shapes","verify","pair","gap")]
    audit_programs(build)
    reverse=trace("precision-reverse")
    def subset(lines,prefix):
        return [x for x in lines if x.startswith(prefix)]
    check(subset(reverse,"shape ")==subset(shapes,"shape ")[::-1],"reversed schedule")
    check(sorted(subset(reverse,"verify "))==sorted(subset(shapes,"verify ")),"shape results")
    for panel in (shapes,reverse):
        print("order",subset(panel,"shape "))
        audit_shapes(build,panel)
    audit_decoder(verify,pair,bench)
    print("PASS recorded matrix fields, 960 samples, 80 reference checks, decoder gates and both panels")


if __name__=="__main__":
    main()
