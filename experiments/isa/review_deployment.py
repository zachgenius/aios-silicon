"""Offline audit of E186–E192 score controls, dispatch changes and paired clocks."""
from statistics import median
from math import isfinite
from review_schedule import panel,one,trace,check


def timing(lines,hosts,order,comparisons,reps=8):
    for key in ("reference ","panel 4096 64 payload "):
        check(one(lines,key)==one(trace("schedule-bench"),key),"E185 inputs and IDs")
    rows=panel(lines,order,64,reps)
    for name in order:
        if name=="default":
            check(one(lines,"BF16 ")==one(trace("schedule-bench"),"BF16 ") and
                  "observer False FA kernels True" in one(lines,"default 29/29 f16 "),"external")
            continue
        check(one(lines,"image "+name+" 16 ")==hosts[name],"host")
        check(lines.count(name+" schedule 1299 1777 0")==reps+1,"layout")
        if name=="scheduled":continue
        enc=[]
        device=[]
        for j in range(-1,reps):
            x,y=map(float,one(lines,f"encoding {j} {name} ").split())
            gpu=float(one(lines,f"gpu_decode {j} {name} "))
            check(all(t>0 and isfinite(t) for t in (x,y,gpu)),"timing")
            if j<0:continue
            a,b,d,g=rows[name][j]
            check(x+g<=a+1 and y+gpu<=d+1,"clock bounds")
            enc.append((x,y))
            device.append(gpu)
        print(name,"median encoding prefill/decode",*[round(median(v),4) for v in zip(*enc)],
              "GPU decode",round(median(device),4))
    for a,b in comparisons:
        for i,label in enumerate(("first","total","decode","GPU prefill")):
            if b=="default" and i==3:continue
            pairs=list(zip(rows[a],rows[b],strict=True))
            delta=[x[i]-y[i] for x,y in pairs]
            print(a,"minus",b,label,"ms",round(median(delta),3),"ratio",
                  round(median(x[i]/y[i] for x,y in pairs),5),"second wins",sum(d>0 for d in delta))


def main():
    base=trace("encode-clock")
    check(one(base,"IDs ")==one(trace("schedule-bench"),"reference "),"baseline IDs")
    hosts={"clocked":one(base,"host ").split()[0],"scheduled":one(trace("schedule-bench"),"image scheduled 16 ")}
    for name in ("straight","joined","reused","deployed"):
        build=trace("deploy-build" if name=="deployed" else name)
        hosts[name]=one(build,"binary ").split()[1]
        verify=trace("deploy-verify" if name=="deployed" else "straight-verify")
        for h in ("scheduled",name):
            check(one(verify,"host "+h+" ")==hosts[h],"verified binary")
        for k in (1,4,64):
            check(one(verify,f"exact {name} {k} ")==one(verify,f"exact scheduled {k} ")==
                  one(trace("straight-verify"),f"exact scheduled {k} "),"full scores")
    check(len([s for s in trace("deploy-verify") if s.startswith("text ")])==5,"native text")
    matrix=trace("matrix-wide")
    for shape,n in (("wideFragments",96),("squareFragments",192)):
        hashes={one(matrix,f"{shape} {i} {j} generated {n} entry ").split()[1]
                for i in (0,1) for j in (0,1)}
        check(len(hashes)==4,"matrix controls")
    print("PASS verified executable identities, full scores, matrix controls and text")
    timing(trace("straight-bench"),hosts,["clocked","straight","joined","reused"],
           [("clocked","straight"),("straight","joined"),("straight","reused"),("clocked","reused")])
    for study,reps in (("deploy-bench",8),("deploy-confirm",4)):
        lines=trace(study)
        print(study)
        for name in ("scheduled","straight","deployed","default"):
            total=[float(one(lines,f"trial {j} {name} ").split()[1]) for j in range(reps)]
            print(name,"total min/max ms",min(total),max(total),"ratio",round(max(total)/min(total),3))
        timing(lines,hosts,["scheduled","straight","deployed","default"],
               [("scheduled","straight"),("straight","deployed"),("scheduled","deployed"),("deployed","default")],reps)
    print("PASS matched E185 request and IDs, 80 measured and 12 warm, balanced positions and predecessors")


if __name__=="__main__":
    main()
