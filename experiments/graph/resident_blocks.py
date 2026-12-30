"""One worker loaded at a time. Each engine receives the same fresh blocks."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from resident_latency import pool,window,prepare,emit
from resident_review import blocks,review


if __name__=="__main__":
    panel=prepare(external=True)
    rows=[]
    for r,mode,delays in blocks():
        with pool(panel,[mode]) as issue:
            for delay in delays:
                x=window(issue,r%2,delay,[],0,33)
                rows.append(dict(x,mode=mode,round=r,test="blocks"))
        print("completed block",r,mode)
    emit(rows)
    review(rows)
    print("PASS isolated matched engines, full generation, all IDs and order checks")
