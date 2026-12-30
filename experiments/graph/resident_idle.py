"""Single timeline worker, no other benchmark model resident."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from resident_latency import emit,pool,prepare,window
from resident_review import review


if __name__=="__main__":
    panel=prepare()
    rows=[]
    with pool(panel,["timeline"]) as issue:
        for r in range(4):
            for offset in (0,1,3,2):
                delay=(0,125,500,2000)[(r+offset)%4]
                x=window(issue,r%2,delay,[],0,1)
                rows.append(dict(x,mode="timeline",round=r,test="idle"))
            print("finished idle round",r)
    emit(rows)
    review(rows)
    print("PASS isolated idle windows, fresh state and all IDs")
