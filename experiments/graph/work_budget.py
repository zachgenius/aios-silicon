"""E312. Counterfactual screens from complete, previously audited panels."""
from math import isfinite
from pathlib import Path
from statistics import mean, median
from wide_review import read, require, show

RESULTS = Path("results")


def single(rows):
    require([p[1:] for p in rows if p[0]=="fixture"] ==
            [["7eee498a35906b5b240de7bd7b2472d9e7ba8ebbc23da058e1f8e4f6b8880db0","rounds","8"]], "fixture")
    records = [p for p in rows if p[0]=="trial" and p[2]=="wide" and p[1]!="-1"]
    require([int(p[1]) for p in records]==list(range(8)), "single coverage")
    values = [tuple(map(float,p[3:6])) for p in records]
    require(all(0<f and 0<d and f+d<=w+.2 and isfinite(w) for f,d,w in values),"phase")
    first,decode,wall = map(mean,zip(*values))
    # Keep the small response overhead in all scenarios.
    show("4K+32 mean ms first, feedback, wall",first,decode,wall)
    show("free feedback speedup",wall/(wall-decode),"free first phase speedup",wall/(wall-first))
    show("half wall target ms",wall/2,"first phase limit with feedback fixed",first-wall/2,
         "required first phase factor",first/(first-wall/2))
    show("joint 2x first and 2x feedback speedup",wall/(wall-(first+decode)/2))


def branches(rows):
    runs = {}
    for p in rows:
        if p[0]=="run":
            require(p[1] in ("solo","time") and p[2]=="4096" and p[4]=="8", "workload")
            width = int(p[3])
            require(width not in runs, "duplicate run")
            runs[width] = current = {}
        elif p[0]=="prime":
            require(p[1]=="4096" and "prime" not in current,"prefix")
            current["prime"] = float(p[2].removeprefix("wall_ms="))
        elif p[0]=="trial":
            n,b,k,m,j = map(int,p[1:6])
            require((n,b,k)==(4096,width,8) and (m,j) not in current, "branch coverage")
            current[m,j] = float(p[6])
    require(set(runs)=={1,2,4,8},"widths")
    for width in (2,4,8):
        t = runs[width]
        require(set(t)=={"prime"}|{(m,j) for m in range(3) for j in range(6)}
                and all(isfinite(x) and x>0 for x in t.values()),"trials")
        prime = t["prime"]
        def ratio(p):
            return median((p+t[0,j])/(p+t[2,j]) for j in range(6))
        # A repeat here is an independent same-cost expansion of the same prefix.
        # This model ignores verification, branch dependencies and scheduler cost.
        crossing = next((r for r in range(1,101) if ratio(prime/r)>=2), None)
        show("width",width,"prime ms",prime,"warm ratio",ratio(0),"one expansion including prime",ratio(prime),
             "even with free expansion",median(1+t[0,j]/prime for j in range(6)),
             "modeled expansions to 2x within 100",crossing)


if __name__=="__main__":
    single(read(RESULTS/"2026-12-25-e311-time.txt"))
    branches(read(RESULTS/"2026-12-24-e257-expansion.txt"))
