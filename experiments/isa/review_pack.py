"""E162. Check the archived plan, verified host, balanced trials and dispatch accounting."""
from statistics import median
from review_matrix import audit,trace,check


def one(lines,prefix):
    row,=[x[len(prefix):] for x in lines if x.startswith(prefix)]
    return row


def confirmation(runs):
    lines=trace("pack-confirm")
    for key in ("native","shared"):
        tag="binary "+key+" "
        check(one(lines,tag)==one(runs,tag),"confirmation image")
    trials=[s.split() for s in lines if s.startswith("prefill ")]
    check(len(trials)==36,"confirmation size")
    deltas=[]
    for j in range(-2,16):
        order=["native","shared"][::1 if j%2==0 else -1]
        pair={}
        for key,fields in zip(order,trials[(j+2)*2:(j+3)*2],strict=True):
            check(fields[:3]==["prefill",str(j),key],"confirmation order")
            wall,gpu=map(float,fields[3:])
            check(0<gpu<=wall<float("inf"),"timers")
            pair[key]=(wall,gpu)
        if j>=0:
            deltas.append([a-b for a,b in zip(pair["native"],pair["shared"],strict=True)])
    for i,name in enumerate(("wall","gpu")):
        diff=[x[i] for x in deltas]
        blocks=[(a+b)/2 for a,b in zip(diff[::2],diff[1::2],strict=True)]
        print(name,"ms saved by order",median(diff[::2]),median(diff[1::2]),
              "median of paired block means",median(blocks),"blocks won",sum(x>0 for x in blocks))
    print("PASS confirmation binaries and 8 order-balanced blocks after two warm pairs")


def main():
    plan=trace("pack-plan")
    profile=trace("pack-cost")
    verified=trace("pack-verify")
    runs=trace("pack-bench")
    previous=trace("matrix-bench")
    signature=one(plan,"PASS identical captured schedules and weights manifest, plan ")
    host=one(runs,"binary shared ")
    check(one(verified,"image "+host+" plan ")==signature,"wrong plan or image")
    for field in ("binary native ","binary llama ","projection native ","verified llama BF16 control "):
        check(one(runs,field)==one(previous,field),"control changed")
    check(one(runs,"projection shared ")==one(runs,"projection native "),"different tile")
    check(any("offloaded 29/29" in x for x in runs) and
          any("K (f16)" in x and "V (f16)" in x for x in runs),"reference placement")
    check(one(verified,"1 full score bytes ")==one(verified,"16 full score bytes "),"score drift")
    totals=[0,0,0]
    for prefix,n in (("packing calls 697 ",15),("packing calls 712 ",1)):
        fields=one(plan,prefix).split()
        for i,value in enumerate((fields[1],fields[3],fields[-1])):
            totals[i]+=n*int(value)
    eligible,skipped,saved=totals
    print("packs before",eligible,"after",eligible-skipped,"saved bytes per direction",saved)
    check(one(runs,"shared requests 14 ")==f"packing issued={eligible-skipped} reused={skipped}","counts")
    for key,factor in (("none",0),("packing",4),("product",1),("both",5)):
        check(int(one(profile,"counts "+key+" "))==eligible*factor,"profile coverage")
    check([x for x in runs if x.startswith(("panel ","reference "))]==
          [x for x in previous if x.startswith(("panel ","reference "))],"inputs or tokens")
    check(sum(x.startswith("trial ") for x in runs)==42,"trial count")
    for k in (12,64):
        rows=audit([x for x in runs if x.startswith(f"trial 4096 {k} ")],["shared","native","llama"],k)
        for key in ("native","llama"):
            pairs=list(zip(rows[key],rows["shared"],strict=True))
            for i,label in enumerate(("first","total")):
                delta=[x[i]-y[i] for x,y in pairs]
                ratios=[x[i]/y[i] for x,y in pairs]
                print(k,label,key,"/ shared",round(median(ratios),5),"wins",sum(x>0 for x in delta),
                      "paired ms",round(median(delta),3),"range",round(min(delta),3),round(max(delta),3))
            print(k,key,"minus shared decode ms",round(median((x[1]-x[0])-(y[1]-y[0]) for x,y in pairs),3))
    confirmation(runs)
    print("PASS plan, coverage, deployment, controls, identical IDs, 36 measured requests and 6 warmups")


if __name__=="__main__":
    main()
