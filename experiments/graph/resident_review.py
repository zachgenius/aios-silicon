"""Offline E392 review. All times are milliseconds."""
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_stats import require,order,KEYS


def values(mode,v,k):
    require(mode in ("base","timeline","llama"),"mode")
    require(len(v)==(15 if mode=="timeline" else 3) and
            all(isfinite(x) for x in v) and min(v[:3])>0,"worker times")
    if mode=="timeline":
        require(v[3]>0 and v[4]>=0 and (v[5]>0 if k>1 else v[4]==v[5]==0),"phase length")
        require(abs(v[2]-sum(v[3:7]))<.000005 and abs(v[6]-sum(v[9:13]))<.000005,
                "timestamp coverage")
        require(min(v[7:])>=-.1 and v[10]>=0 and v[11]>=0,"timeline order")


def check_window(x):
    mode=x["mode"]
    require(x["deadline"]>=0 and x["elapsed"]>=x["busy"]>=0 and
            x["elapsed"]>=x["deadline"]-.1,"arrival time")
    require(len(x["peers"])==len(x["other"]) and x["prefix"] in (0,1),"interval")
    for t in x["other"]:values("base",t,x["work"])
    require(sum(t[0] for t in x["other"])<=x["busy"]+.001,"peer time")
    values(mode,x["setup"],1)
    for key in ("first","second"):values(mode,x[key],x["outputs"])


def describe(label,rows):
    def med(col):return round(median(col),5)
    print(label,len(rows),"elapsed",med(x["elapsed"] for x in rows),
          "busy",med(x["busy"] for x in rows),
          "late>10ms",sum(x["elapsed"]>x["deadline"]+10 for x in rows))
    for key in ("first","second"):
        times=[x[key] for x in rows]
        print(key,"medians",*[med(col) for col in zip(*times,strict=True)],
              "wall range",round(min(t[0] for t in times),3),round(max(t[0] for t in times),3))
        if rows[0]["mode"]=="timeline":
            print(key,"gap >10ms",sum(t[11]>10 for t in times),"of",len(times),
                  "range",min(t[11] for t in times),max(t[11] for t in times))
    print("first minus second wall",med(x["first"][0]-x["second"][0] for x in rows))


def sequence(r,options):
    require(len(options)==6,"six balanced conditions")
    return [options[KEYS.index(tag)] for tag in order(r)]


def peer_trials(block):
    # Each session holds 18 trials, or 55 target submissions with the warmup.
    # Cross two deadlines with two work sizes. At each deadline each count
    # appears in each order slot once over the two work sizes.
    for r in range(3*block,3*block+3):
        delay=(875,1500,1500,875)[block]
        work=(1,7,1,7)[block]
        shift=r%3+3*int(work==7)
        for active in sequence(shift,range(6)):
            peers=[1+(r+j%active)%5 for j in range(5)] if active else []
            yield r,delay,work,peers


def blocks():
    # For each prefix the three engines visit every slot. Reverse the
    # order for the second prefix and alternate which delay comes first.
    modes=("base","llama","timeline")
    for r in range(6):
        j=r//2
        seq=modes[j:]+modes[:j]
        for mode in seq[::-1] if r%2 else seq:
            yield r,mode,(1500,0) if r in (1,2,5) else (0,1500)


def compare_blocks(rows,immediate=0):
    require([(x["round"],x["mode"],x["deadline"]) for x in rows]==
            [(r,m,d or immediate) for r,m,ds in blocks() for d in ds],"block order")
    times={(x["round"],x["mode"],x["deadline"]):x for x in rows}
    for mode in ("base","llama","timeline"):
        first=[times[r,mode,1500]["first"][0]-times[r,mode,immediate]["first"][0] for r in range(6)]
        print(mode,"idle minus immediate wall median ms" if not immediate else "1500 minus 875 wall median ms",round(median(first),4),
              "range",round(min(first),4),round(max(first),4),"positive",sum(d>0 for d in first))
    for d in (immediate,1500):
        for which in ("first","second"):
            def series(m):
                return [times[r,m,d][which][0] for r in range(6)]
            base=series("base")
            for m in ("llama","timeline"):
                other=series(m)
                ratios=[a/b-1 for a,b in zip(base,other,strict=True)]
                variation=[v for vs in (base,other) for pair in (vs[::2],vs[1::2])
                           for v in (abs(t/median(pair)-1) for t in pair)]
                spread=sorted(variation)[8]
                print(d,which,"base/"+m,"paired %",round(100*median(ratios),3),
                      "wins",sum(r<0 for r in ratios),"of 6","within-prefix p75 abs %",
                      round(100*spread,3),"range %",round(100*min(ratios),2),round(100*max(ratios),2))


def choices(test):
    require(test in ("hold","cycle"),"residency panel")
    modes=("off","buffers","commands","both") if test=="hold" else ("off","buffers","queue","renew")
    for r in range(4):
        for offset in (0,1,3,2):
            setting=modes[(r+offset)%4]
            yield r,setting,"timeline",1


def compare_hold(rows):
    test=rows[0]["test"]
    count=3 if test=="cycle" else 2
    require([(x["round"],x["setting"],x["mode"],x["outputs"],x["prefix"],x.get("position",i%count))
             for i,x in enumerate(rows)]==
            [(r,s,m,k,(r+j)%2,j) for r,s,m,k in choices(test) for j in range(count)],
            "residency coverage")
    by_setting=defaultdict(dict)
    for i,x in enumerate(rows):by_setting[x["setting"]][x["round"],i%count]=x
    if test=="cycle":
        for setting,group in sorted(by_setting.items()):
            for j in range(count):
                v=[group[r,j]["first"] for r in range(4)]
                print("cycle",setting,j,"gaps >10ms",sum(t[11]>10 for t in v),
                      "median gap",round(median(t[11] for t in v),5),
                      "median wall",round(median(t[0] for t in v),4))
    control=by_setting["off"]
    for s,group in by_setting.items():
        if s=="off":continue
        fields=[("first",0),("second",0)]
        if rows[0]["mode"]=="timeline":fields+=[("first",8),("first",11)]
        for label,pos in fields:
            dif=[x[label][pos]-control[p][label][pos] for p,x in group.items()]
            print("vs off",s,label,pos,"paired ms",round(median(dif),5),
                  "wins",sum(d<0 for d in dif),"of",len(dif),
                  "range",round(min(dif),5),round(max(dif),5))


def confirm_order():
    for r,engine,_ in blocks():
        if engine=="timeline":
            yield r,"queue","base","queue"
        else:
            yield r,engine,engine,None


def compare_confirmation(rows):
    require([(x["round"],x["engine"],x["mode"],x["position"],x["prefix"]) for x in rows]==
            [(r,e,m,j,(r+j)%2) for r,e,m,_ in confirm_order() for j in range(3)],
            "confirmation order")
    times={(x["round"],x["engine"],x["position"]):x for x in rows}
    for key in ("first","second"):
        for positions in ((0,),(1,2),(0,1,2)):
            def series(e):
                return [times[r,e,j][key][0] for r in range(6) for j in positions]
            for e in ("base","queue","llama"):
                v=series(e)
                print(key,positions,e,"wall",round(median(v),4),"range",round(min(v),4),round(max(v),4))
            for a,b in (("queue","base"),("base","llama"),("queue","llama")):
                u,v=series(a),series(b)
                d=[x-y for x,y in zip(u,v,strict=True)]
                pct=[100*(x/y-1) for x,y in zip(u,v,strict=True)]
                print(key,positions,a+"/"+b,"paired ms",round(median(d),4),
                      "paired %",round(median(pct),3),"wins",sum(x<0 for x in d),"of",len(d))


def review(rows):
    test=rows[0]["test"]
    require(all(x["test"]==test for x in rows),"mixed panel")
    groups=defaultdict(list)
    for x in rows:
        check_window(x)
        if test in ("idle","boundary"):
            require(x["mode"]=="timeline" and x["work"]==0 and x["outputs"]==1 and
                    x["prefix"]==x["round"]%2 and not x["peers"],"idle condition")
            groups[x["deadline"]].append(x)
        elif test=="peers":
            require(x["mode"]=="timeline" and x["outputs"]==1 and
                    x["prefix"]==x["round"]%2,"peer target")
            groups[x["deadline"],x["work"],len(set(x["peers"]))].append(x)
        elif test in ("blocks","paced"):
            if test=="paced":require(x["repeat_ms"]>=874.9,"repeat delay")
            require(x["outputs"]==33 and x["prefix"]==x["round"]%2 and not x["peers"]
                    and x["work"]==0,"full target")
            groups[x["mode"],x["deadline"]].append(x)
        elif test in ("hold","cycle"):
            require(x["deadline"]==1500 and x["work"]==0 and not x["peers"],"residency target")
            groups[x["setting"]].append(x)
        elif test=="confirm":
            require(x["deadline"]==1500 and x["repeat_ms"]>=874.9 and x["outputs"]==33 and
                    not x["peers"] and x["work"]==0,"confirmed workload")
        else:
            raise ValueError("unknown test")
    if test=="idle":
        require([x["deadline"] for x in rows]==[(0,125,500,2000)[(r+j)%4]
                for r in range(4) for j in (0,1,3,2)],"idle order")
        require(all([x["round"] for x in g]==list(range(4)) for g in groups.values()),"idle coverage")
    if test=="peers":
        require([(x["round"],x["deadline"],x["work"],x["peers"]) for x in rows]==
                [y for block in range(4) for y in peer_trials(block)],"peer coverage")
    if test=="boundary":
        require([(x["round"],x["deadline"]) for x in rows]==[(r,d) for r in range(6)
                for d in sequence(r,(625,875,1000,1125,1500,2000))],"boundary order")
    for key,g in sorted(groups.items()):describe(key,g)
    if test in ("blocks","paced"):compare_blocks(rows,875 if test=="paced" else 0)
    if test in ("hold","cycle"):compare_hold(rows)
    if test=="confirm":compare_confirmation(rows)


def load(path):
    lines=Path(path).read_text().splitlines()
    require("Clean working tree" in lines and lines[-1]=="Suite exit=0","trace header")
    result=[json.loads(x[12:]) for x in lines if x.startswith("observation ")]
    require(result,"missing observations")
    return result


if __name__=="__main__":
    require(len(sys.argv)>1,"supply trace paths")
    for path in sys.argv[1:]:review(load(path))
