"""E165. Offline comparisons of warm requests matched by order and context."""
import json
from collections import Counter
from statistics import median
from math import isfinite
from probes import check
from review_matrix import trace

NAMES=("aios","default","batch256","off16","off32","auto32")


def main():
    graph=trace("gap-graph")
    data=trace("gap-time")
    def one(rows,prefix):
        result,=[s[len(prefix):] for s in rows if s.startswith(prefix)]
        return result
    check(one(graph,"BF16 ")==one(data,"BF16 "),"image mismatch")
    check(one(data,"request 4096 64 ")==one(trace("matched-kv"),"payload "),"4K prompt")
    check("auto32 graph CPY f32[4456448] f16[4456448] -> f16 calls=56 elements=249561088" in graph,
          "conversion control")
    for name in NAMES[1:]:
        node="SOFT_MAX" if name.startswith("off") else "FLASH_ATTN_EXT"
        check("calls=28 " in one(graph,name+" graph "+node),"attention graph")
        check("observer False" in one(data,name+" 29/29 "),"observer enabled")
    check(sum(s.startswith("trial ") for s in data)==126,"trial count")
    for n in (256,2048,4096):
        ids={name:json.loads(one(data,f"tokens {n} {name} ")) for name in NAMES}
        check(all(len(x)==64 for x in ids.values()),"output length")
        check(ids["aios"]==ids["default"],"primary output mismatch")
        rows={name:[] for name in NAMES}
        order={j:[] for j in range(-1,6)}
        timings=[]
        for line in data:
            if not line.startswith("trial "):continue
            _,j,size,name,a,b,c,g,h=line.split()
            if int(size)!=n:continue
            j=int(j)
            order[j].append(name)
            a,b,c=map(float,(a,b,c))
            check(0<a<b<=c+0.05 and isfinite(c),"timers")
            if j<0:continue
            rows[name].append((a,b-a,b,c,63000/(b-a),c-b))
            if name=="aios":
                g,h=float(g),float(h)
                check(0<g<h and g<=a and h<=b,"gpu timing")
                timings.append((g,h-g,a-g,b-a-h+g))
        positions=Counter()
        neighbors=Counter()
        for j,keys in order.items():
            check(len(keys)==6 and set(keys)==set(NAMES),"missing engine")
            if j>=0:
                positions.update(enumerate(keys))
                neighbors.update(zip(keys,keys[1:]))
        check(len(positions)==36 and len(neighbors)==30,"unbalanced")
        print(n,"first, decode, total, client ms, tokens/s, client overhead ms")
        for name,samples in rows.items():
            delta=[i for i,(x,y) in enumerate(zip(ids["aios"],ids[name])) if x!=y]
            print(n,name,*(round(median(v),3) for v in zip(*samples)),
                  "prefix",delta[0] if delta else 64,"matched",64-len(delta))
        print(n,"AIOS GPU first/decode and remaining first/decode ms",*(round(median(v),3) for v in zip(*timings)))
        for left,right in (("aios","default"),("aios","batch256"),("batch256","default"),
                           ("off16","default"),("off32","off16"),("auto32","off32"),
                           ("aios","off32"),("aios","off16")):
            if ids[left]!=ids[right]:
                print(n,"skip divergent histories",left,right)
                continue
            pairs=list(zip(rows[left],rows[right],strict=True))
            gaps=[[x[i]-y[i] for x,y in pairs] for i in range(4)]
            print(n,left,"minus",right,"ms",*(round(median(v),3) for v in gaps),
                  "positive counts",*(sum(x>0 for x in v) for v in gaps))
            if (left,right)==("aios","default"):
                print(n,"paired total ratio",round(median(x[2]/y[2] for x,y in pairs),4),
                      "first gap range",round(min(gaps[0]),3),round(max(gaps[0]),3),
                      "post-first ms per token",round(median(gaps[1])/63,4))
    print("PASS workload, placement, 108 timed requests, 18 warmups, ranks and predecessors")


if __name__=="__main__":
    main()
