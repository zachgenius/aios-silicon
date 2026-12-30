"""Review E401 launch, shape-change and steady-state costs offline."""
from math import isfinite
from pathlib import Path
from statistics import median
import json
import re
import sys

MODES=("depth","lean")
PAIRS=((0,4),(1,3),(2,5),(6,13))
SIZES=((8,4),(4,8),(8,1),(4,1))


def groups(r):
    return [(r+j)%4 for j in range(4)]


def schedule(r,reverse):
    for j,g in enumerate(groups(r)):
        a,b=PAIRS[g]
        if reverse:a,b=b,a
        phases=[("change",a)] if j else [("launch",a),("settle",b)]
        phases.extend(("warm",i) for i in (a,b,b,a))
        for h,(phase,i) in enumerate(phases):
            for m in MODES[::-1] if (h+r+j+reverse)%2 else MODES:
                yield [r,g,phase,i,m]


def review(rows,reverse):
    if [v[:-1] for v in rows]!=[v for r in range(4) for v in schedule(r,reverse)]:
        raise ValueError("missing or reordered measurements")
    if any(len(t)!=3 or not all(isfinite(x) and x>0 for x in t) for *_,t in rows):
        raise ValueError("invalid duration")
    pairs=[]
    for a,b in zip(rows[::2],rows[1::2]):
        if a[4]=="lean":a,b=b,a
        pairs.append((a[1],a[2],a[5],b[5]))
    for mode in ("launch","change","warm"):
        for g in (range(4) if mode=="warm" else [None]):
            for c,kind in enumerate(("client","native","gpu")):
                xy=[(a[c],b[c]) for i,s,a,b in pairs if s==mode and (g is None or g==i)]
                print(mode,*(SIZES[g] if g is not None else ["all"]),kind,"pairs",len(xy),
                      "ms",*(round(median(values),4) for values in zip(*xy)),
                      "delta_ms",round(median(y-x for x,y in xy),4),
                      "delta_pct",round(median(100*(y/x-1) for x,y in xy),3),
                      "lean_wins",sum(y<x for x,y in xy))


def replay(path):
    lines=Path(path).read_text().splitlines()
    if "Clean working tree" not in lines or lines[-2:]!=["PASS exact E401 timed outputs","Suite exit=0"]:
        raise ValueError("unclean or incomplete")
    reverse,=[int(s.split()[1]) for s in lines if s.startswith("reverse ")]
    if reverse not in (0,1):raise ValueError("order")
    scratch=131072 if "direct state" in lines else 1048576
    expected=[]
    sizes=[]
    for r in range(4):
        modes=[v[4] for v in schedule(r,reverse) if v[2]=="launch"]
        expected.extend(f"{m}_generate fork jobs=21 submissions=21 waits=21 branches={120+SIZES[r][0]} backup=0"
                        for m in reversed(modes))
        for g in groups(r):
            b,k=SIZES[g]
            sizes.append((b,int(k>1),b*(23778048+scratch*(k>1))))
    if [s for s in lines if " jobs=" in s]!=expected:raise ValueError("worker counts")
    records=[re.fullmatch(r"lean_generate lean b=(\d+) deep=(\d+) bytes=(\d+) setup_ms=([0-9.]+)",s)
             for s in lines if s.startswith("lean_generate lean ")]
    if [tuple(map(int,m.groups()[:3])) for m in records]!=sizes:raise ValueError("buffer sizes")
    review([json.loads(s[6:]) for s in lines if s.startswith("trial ")],reverse)
    setup=[float(m[4]) for m in records]
    print("setup_ms median",round(median(setup),4),"max",max(setup))


if __name__=="__main__":
    replay(sys.argv[1])
