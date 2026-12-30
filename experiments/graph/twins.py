"""E396. Two independent copies of narrow and one paired worker."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_run import snapshot
from paired_check import validated
from prefix_check import data,pool
from twin_review import schedule,report


if __name__=="__main__":
    validated()
    panel=data()
    rows=[]
    for r in range(6):
        before=snapshot()
        batch=[]
        with pool(panel,["base","base","paired"]) as issue:
            for k,i,order in schedule(r):
                n=len(panel["held"][i][1])
                batch.append([r,k,i,order,[issue(j,i,n,k,held=True) for j in order]])
            after=snapshot()
        print("conditions",r,before,after)
        for row in batch:print("triple",json.dumps(row,allow_nan=False,separators=(",",":")))
        rows.extend(batch)
    report(rows)
    print("PASS paired worker, two independent controls and all trajectories")
