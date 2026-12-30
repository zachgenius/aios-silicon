"""E394. Match request order across singly resident engines."""
from pathlib import Path
import json
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prefix_check import check,data,pool,request
from phase_stats import KEYS,order
from held_run import snapshot


def schedule(r):
    # Across six rounds each length visits every pair position and each
    # prefix gets both slots. Alternate the two output-count blocks too.
    indices=[KEYS.index(m)+6*((r+j)%2) for m in order(r) for j in range(2)]
    return [(k,i) for k in ((1,33) if r%2==0 else (33,1)) for i in indices]


def run(launches):
    panel=data()
    for key in ("batt","therm"):
        print(subprocess.check_output(["/usr/bin/pmset","-g",key],text=True).strip())
    for r in range(6):
        jobs=schedule(r)
        check(len(set(jobs))==24,"block coverage")
        for mode in launches(r):
            print("starting prefixes",r,mode)
            before=snapshot()
            with pool(panel,[mode]) as issue:
                times=[request(issue,panel,i,k) for k,i in jobs]
                after=snapshot()
            row=dict(round=r,mode=mode,jobs=jobs,times=times,before=before,after=after)
            print("prefix_block",json.dumps(row,separators=(",",":"),allow_nan=False))
    print("PASS all lengths, direct 1 and 33 outputs, IDs, routes and single submissions")


if __name__=="__main__":
    run(order)
