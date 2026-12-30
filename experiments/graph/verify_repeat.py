"""E354. Adjacent full requests avoid subtracting noisy first-token measurements."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_check import ROOT,EXE,DISABLED,check,run
from verify_time import report


def main():
    check(sys.flags.no_site and sys.flags.isolated,"isolated Python")
    data = (ROOT/"fresh.json").read_bytes()
    spec = json.loads(data)
    cases = spec["cases"]
    check(spec["host"]==sha256(EXE.read_bytes()).hexdigest() and len(cases)==6,"panel")
    print("host",spec["host"],"panel",sha256(data).hexdigest())
    jobs = []
    for rep in range(-1,4):
        for i in range(6):
            j = (i+rep)%6
            jobs.append((rep,j,(j+rep)%2))
    rows = [(cases[j]["ids"],33,DISABLED,"suffix" if m else None)
            for _,j,first in jobs for m in (first,1-first)]
    results = iter(run(rows))
    pairs = [[] for c in cases]
    for rep,j,first in jobs:
        a,b = next(results),next(results)
        if first:
            a,b = b,a
        c = cases[j]
        check(a[:2]==b[:2]==(c["digests"][1],c["gold"]),"repeated outputs")
        print("rep",rep,c["name"],"causal first",first,"path",b[2],"GPU/wall serial causal",a[3:],b[3:])
        if rep>=0:
            pairs[j].append((a[4],b[4]))
    for c,p in zip(cases,pairs,strict=True):
        print(c["name"],"wall ms",*map(median,zip(*p)))
        report("paired full ratio",[x/y for x,y in p])
    print("PASS 24 adjacent pairs, six warmup pairs excluded, exact trajectories")


if __name__=="__main__":
    main()
