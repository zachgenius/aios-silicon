"""E395. Interleave only single-output requests to shorten the gap between controls."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired_check import validated
from paired_first_review import report,jobs
from paired_review import launches
from prefix_check import data,pool
from held_run import snapshot


if __name__=="__main__":
    validated()
    panel=data()
    rows=[]
    for s in range(6):
        engines=launches(s)
        before=snapshot()
        session=[]
        with pool(panel,engines) as issue:
            for j,i,order in jobs(s):
                n=len(panel["held"][i][1])
                v={e:issue(engines.index(e),i,n,1,held=True) for e in order}
                session.append([s,j,i,v])
            after=snapshot()
        print("conditions",s,before,after)
        for row in session:print("first_pair",json.dumps(row,separators=(",",":"),allow_nan=False))
        rows.extend(session)
    report(rows)
    print("PASS interleaved direct first selection, controls, IDs and request limits")
