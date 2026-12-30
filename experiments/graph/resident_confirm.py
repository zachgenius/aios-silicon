"""Hold the engine and prior requests constant across repeated production windows."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from resident_latency import pool,prepare,window,emit
from resident_review import confirm_order,review


if __name__=="__main__":
    panel=prepare(external=True)
    rows=[]
    for r,engine,mode,hold in confirm_order():
        with pool(panel,[mode],hold=hold) as issue:
            for j in range(3):
                x=window(issue,(r+j)%2,1500,[],0,33,repeat_delay=875)
                rows.append(dict(x,round=r,position=j,engine=engine,mode=mode,test="confirm"))
        print("confirmed",r,engine)
    emit(rows)
    review(rows)
    print("PASS repeated 6 + 33 production windows, no stage timestamps, all IDs")
