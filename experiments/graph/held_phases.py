"""Check where the steady-state time goes, in separate eight-request launches."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_check import panel_data,request,pool
from held_run import snapshot
from phase_build import verify_images
from phase_stats import order
from held_phase_review import report


if __name__=="__main__":
    verify_images()
    panel=panel_data()
    rows=[]
    for r in range(6):
        indices=[(r+i)%8 for i in range(8)]
        if r%2:indices.reverse()
        for mode in order(r):
            print("starting phases",r,mode)
            before=snapshot()
            with pool(panel,[mode]) as issue:
                times=[request(issue,panel,i) for i in indices]
                after=snapshot()
            row=dict(round=r,mode=mode,indices=indices,times=times,before=before,after=after)
            print("phase_block",json.dumps(row,allow_nan=False,separators=(",",":")))
            rows.append(row)
    report(rows)
    print("PASS isolated blocks, verified routes, single submissions and greedy IDs")
