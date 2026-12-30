"""E391 follow-up. Time fresh requests in pairs on each resident worker."""
from pathlib import Path
from statistics import median
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_stats import KEYS,report,summary,require as check


def review(data):
    check(len(data)==50,"one excluded warmup pair and 24 measured pairs")
    last=None
    for a,b in zip(data[::2],data[1::2],strict=True):
        check(a[:4]==b[:4] and tuple(a[4])==tuple(b[4]),"paired request")
        check(next(iter(a[4]))!=last,"consecutive identity")
        last=next(reversed(b[4]))
    for i,tag in enumerate(("switch","repeat")):
        rows=data[i::2]
        print("condition",tag)
        for key in ("sample","old"):
            for row in rows:
                x=row[4][key]
                wall,worker,gpu,first,gap,tail,outside,*rest=x
                check(len(rest)==8 and all(v>=-.1 for v in rest) and
                      abs(sum(rest[2:6])-outside)<.000005,"timeline components")
                # Last value is the duration of commit() and overlaps the GPU timeline.
                check(-.01<=worker-(sum(rest[:7])+first+gap+tail)<wall,"host coverage")
            for n in (6,32):
                a=[v[key] for _,_,m,_,v in rows[1:] if m==n]
                print("parts",tag,key,n,"ms",*[round(median(col),5)
                      for col in list(zip(*a,strict=True))[7:]])
        # Reapply the E391 gate to the same stage boundaries.
        report([[r,name,n,k,{key:x[:7] for key,x in v.items()}] for r,name,n,k,v in rows],False)
    for n in (6,32):
        values=[row[-1] for row in data[2:] if row[2]==n]
        def compare(label,metric):
            a=[metric(v) for v in values]
            summary("repeat/switch "+label+" "+str(n),a[1::2],a[::2])
        for key in KEYS:
            compare(key,lambda v:v[key][0])
        compare("feedback",lambda v:v["sample"][5])


if __name__=="__main__":
    if len(sys.argv)==2:
        logs=Path(sys.argv[1]).read_text().splitlines()
        check("Clean working tree" in logs and logs[-1]=="Suite exit=0","invalid trace")
        review([json.loads(s[5:]) for s in logs if s.startswith("pair ")])
    else:
        check(len(sys.argv)==1,"supply one trace")
        from phase_time import verify_images,verify,cases,collect
        verify_images()
        verify()
        panel=cases()
        data=collect(panel[6,59]+panel[32,33],paired=True)
        for row in data:
            print("pair",json.dumps(row,separators=(",",":"),allow_nan=False))
        review(data)
        print("PASS paired resident workers, stage and reset times, one submission, greedy IDs")
