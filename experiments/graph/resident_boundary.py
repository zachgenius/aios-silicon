"""Probe the single-worker transition between half a second and two seconds."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from resident_latency import emit,pool,prepare,window
from resident_review import review,sequence

if __name__=="__main__":
    panel=prepare()
    rows=[]
    for start in (0,3):
        with pool(panel,["timeline"]) as issue:
            for r in range(start,start+3):
                for delay in sequence(r,(625,875,1000,1125,1500,2000)):
                    x=window(issue,r%2,delay,[],0,1)
                    rows.append(dict(x,mode="timeline",round=r,test="boundary"))
                print("finished boundary round",r)
    emit(rows)
    review(rows)
    print("PASS two isolated sessions with balanced intervals")
