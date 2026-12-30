"""Keep all six processes open, varying only the work sent between target requests."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from resident_latency import emit,pool,prepare,window
from resident_review import review,peer_trials


if __name__=="__main__":
    panel=prepare()
    rows=[]
    for block in range(4):
        with pool(panel,["timeline"]+["base"]*5) as issue:
            for r,delay,work,peers in peer_trials(block):
                x=window(issue,r%2,delay,peers,work,1)
                rows.append(dict(x,mode="timeline",round=r,test="peers"))
                if len(rows)%6==0:print("peer trials",len(rows),"of 72")
    emit(rows)
    review(rows)
    print("PASS balanced active peer counts, matched inputs and all IDs")
