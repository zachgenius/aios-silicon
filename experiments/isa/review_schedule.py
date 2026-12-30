"""E185. Audit the original measured records without loading model data or using the GPU."""
import ast
from collections import Counter
from math import isclose,isfinite
from statistics import median
from review_attention import trace,one,check
from schedule_build import choose,OPTIONS


def panel(lines,names,k,reps):
    trials=[s.split() for s in lines if s.startswith("trial ")]
    check(len(trials)==4*(reps+1),"trials")
    rows={key:[] for key in names}
    positions,edges=Counter(),Counter()
    for j in range(-1,reps):
        order=[]
        for _,r,name,a,b,g,tag,count in trials[4*j+4:4*j+8]:
            check(int(r)==j and int(count)==k and tag=="matched","IDs")
            a,b,g=map(float,(a,b,g))
            check(0<a<b and isfinite(b) and (g==0 if name=="default" else 0<g<=a),"timers")
            order.append(name)
            if j>=0:rows[name].append((a,b,b-a,g))
        check(set(order)==set(names),"paths")
        if j>=0:
            positions.update(enumerate(order))
            edges.update(zip(order,order[1:]))
    check(len(positions)==16 and len(edges)==12 and
          set(positions.values())==set(edges.values())=={reps//4},"balance")
    for name,values in rows.items():
        tps=median(1000*(k-1)/v[2] for v in values)
        check(isclose(tps,float(one(lines,"median "+name+" ").split()[-1])),"throughput")
        print(k,name,"first total decode GPU-first",*[round(median(a),3) for a in zip(*values)],
              "tokens/s",round(tps,3))
    return rows


def main():
    profile=trace("decode-profile")
    for n in (512,4096):
        trials=[s.split() for s in profile if s.startswith("trial "+str(n)+" ")]
        check(len(trials)==20,"profile")
        samples={}
        for _,_,j,key,a,b,c,d,t in trials:
            check(isclose((float(d)-float(c))/23,float(t)),"GPU per step")
            samples[int(j),key]=float(t)
        for key in ("linear","score","value"):
            dt=median(samples[j,key]-samples[j,"none"] for j in range(4))
            check(isclose(dt,float(one(profile,f"extra ms {n} {key} ").split()[0])),"repeat")
            print(n,key,"additional GPU ms",round(dt,4))
    build=trace("single-build")
    verify=trace("single-verify")
    screen=trace("single-screen")
    shapes=trace("split-shapes")
    link=trace("schedule-build")
    bench=trace("schedule-bench")
    prior=trace("precision-gap")
    for bits in (16,32):
        host=one(build,f"single{bits} host ")
        check(host==one(verify,f"host {bits} "),"build")
    check([s for s in verify if s.startswith("decision ")]==[
          "decision 32 8 accept","decision 32 16 accept","decision 32 32 accept","decision 16 16 reject"],"gate")
    for label,n in (("checkpoint",32),("boundary",56),("long",64)):
        rows=[s.split() for s in verify if s.startswith(label+" aligned ")]
        check(len(rows)==4,"checks")
        for j,row in enumerate(rows):
            check(int(row[2])==n and (float(row[4])<1e-4)==(j<3) and
                  int(row[6])==(0 if j<3 else n) and row[-1]=="[]","numeric")
    counts=Counter()
    for (m,k),choice in choose(shapes).items():
        check(one(link,f"choice {m} {k} ")==OPTIONS[choice],"projection")
        row,=[x.split() for x in shapes if x.startswith(f"check {m} {k} ") and x.split()[4]==OPTIONS[choice]]
        check(row[-1]=="exact=1","bitwise")
        counts[choice]+=int(row[3])
    expected="schedule "+" ".join(str(counts[j]) for j in range(3))
    check(sum(counts.values())==3076 and one(link,"schedule ").startswith(expected[9:]) and
          bench.count("scheduled "+expected)==9,"schedule")
    screenRows=panel(screen,["frozen","8","16","32"],24,4)
    width=min(("8","16","32"),key=lambda w:median(a[2] for a in screenRows[w]))
    check(one(screen,"fastest candidate by median decode ms ")==width,"selection")
    single=one(verify,"host 32 ")
    check(single==one(screen,f"image {width} {width} ")==one(bench,f"image single {width} "),"single")
    check(one(link,f"width {width} host ")==one(bench,f"image scheduled {width} "),"scheduled")
    check(one(screen,"image frozen 0 ")==one(bench,"image frozen 0 ")==one(prior,"fused "),"prior")
    for key in ("BF16 ","panel 4096 64 payload ","reference "):
        check(one(bench,key)==one(prior,key),"controls")
    check(ast.literal_eval(one(screen,"reference "))==ast.literal_eval(one(bench,"reference "))[:24],"IDs")
    check("observer False FA kernels True" in one(bench,"default 29/29 f16 "),"external")
    for n in (52,64):
        scores=[s for s in link if s.startswith(f"rows 32 {width} {n} ")]
        check(len(scores)==2 and scores[0]==scores[1] and (n==52 or scores[0] in verify),"layout")
    rows=panel(bench,["frozen","single","scheduled","default"],64,8)
    for a,b in (("frozen","single"),("single","scheduled"),("frozen","scheduled"),
                ("scheduled","default"),("frozen","default")):
        for i,key in enumerate(("first","total","decode","gpu")):
            if b=="default" and i==3:continue
            pairs=list(zip(rows[a],rows[b],strict=True))
            dt=[x[i]-y[i] for x,y in pairs]
            print(a,"minus",b,key,"ms",round(median(dt),3),"ratio",round(median(x[i]/y[i] for x,y in pairs),5),
                  "second wins",sum(t>0 for t in dt))
    print("PASS profile, score gates, scheduling, binary identity, workload and 48 measured requests")


if __name__=="__main__":
    main()
