"""Pool the forward and reverse samples. Fail on coverage or timing drift."""
import json
import math
from pathlib import Path
from statistics import median


def check(ok,message):
    if not ok:
        raise ValueError(message)


def read(name,prefix):
    text=Path(f"results/2026-12-23-perf-{name}.txt").read_text()
    check("Clean working tree" in text and text.endswith("Suite exit=0\n"),name)
    return [json.loads(s[len(prefix):]) for s in text.splitlines() if s.startswith(prefix)]


def stats(rows,k):
    a=[x[k] for x in rows]
    check(all(0<v and math.isfinite(v) for v in a),k)
    return f"{median(a):.2f} [{min(a):.2f},{max(a):.2f}]"


def summary(name,rows,match):
    print(name,len(rows),"first_ms",stats(rows,"first"),"total_ms",stats(rows,"total"),
          "decode_tps",stats(rows,"rate"),"overall_tps",stats(rows,"overall"),"matches",match)
    return median(r["rate"] for r in rows)


def q3():
    data=read("step-perf","q3 ")
    check(len(data)==27,"Qwen3 row count")
    ref={}
    speed={}
    for name in ("gpu","pipe","cpu","specialized","external"):
        rows=[x for x in data if x["name"]==name]
        expected={(r,j,r if j!=2 else 1-r) for r in range(1 if name=="cpu" else 2) for j in (1,2,3)}
        check({(x["repeat"],x["trial"],x["prompt"]) for x in rows}==expected,"Qwen3 coverage")
        matches=0
        for x in rows:
            ids=x["ids"]
            check(len(ids)==12 and not set(ids).intersection((151643,151645)),"generation length")
            check(0<x["first"]<x["total"],"phase")
            x["rate"]=11000/(x["total"]-x["first"])
            x["overall"]=12000/x["total"]
            same=ref.setdefault(x["prompt"],ids)==ids
            if name!="external":
                check(same,"AIOS ID drift")
            matches+=int(same)
        speed[name]=summary(name,rows,matches)
        if name=="gpu":
            print("generic decode ms/step",stats([dict(step=(x["total"]-x["first"])/11) for x in rows],"step"),
                  "GPU",stats(rows,"gpu_ms"),"through encoder close",stats(rows,"setup_ms"))
    print("first greedy IDs",ref)
    print("relative to generic GPU",{k:round(v/speed["gpu"],3) for k,v in speed.items()})


def q4():
    data=[]
    for i,name in enumerate(("bench","reverse")):
        rows=read("after91-"+name,"sample ")
        check(len(rows)==27,"Qwen4 row count")
        for r in rows:
            check(r["n"]==32 and r["after"]==31 and r["stop"]=="length","token count")
            r.update(order=i,total=r["wall"],rate=31000/r["decode"],overall=32000/r["wall"])
            data.append(r)
    speed={}
    ref={}
    for name in ("target","oracle","splash"):
        rows=[x for x in data if x["engine"]==name]
        keys={(i,j,k) for i in range(2) for j in range(3) for k in range(3)}
        check({(x["order"],x["prompt"],x["trial"]) for x in rows}==keys,"Qwen4 coverage")
        matches=sum(ref.setdefault(x["prompt"],x["digest"])==x["digest"] for x in rows)
        speed[name]=summary(name,rows,matches)
        print("median decode by prompt",[round(median(x["rate"] for x in rows if x["prompt"]==j),2)
                                        for j in range(3)])
        if name=="splash":
            print("accepted/drafted",sum(x["accepted"] for x in rows),sum(x["draft"] for x in rows))
    print("relative to target",{k:round(v/speed["target"],3) for k,v in speed.items()})


if __name__=="__main__":
    q3()
    q4()
