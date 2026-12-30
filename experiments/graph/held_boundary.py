"""Follow up the delay outside the GPU interval with the same executable per pair."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_check import panel_data,pool,check,digest,image
from held_run import snapshot,pause
from held_boundary_review import report,PROBE


if __name__=="__main__":
    panel=panel_data()
    check(digest(image("narrow")/"hold_phase")==PROBE,"E392 probe changed")
    rows=[]
    for r in range(8):
        order=("off","queue") if r%4 in (0,3) else ("queue","off")
        for policy in order:
            print("starting boundary",r,policy)
            before=snapshot()
            with pool(panel,["timeline"],hold=policy) as issue:
                row=pause(issue,panel,r,delays=(1.5,5))
                after=snapshot()
            row.update(policy=policy,before=before,after=after)
            rows.append(row)
            print("boundary",json.dumps(row,allow_nan=False,separators=(",",":")))
    report(rows)
    print("PASS matched boundaries, calibrated clocks and all greedy IDs")
