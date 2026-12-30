"""E392. Isolate which explicit residency requests affect the next fresh prompt."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from resident_latency import emit,pool,prepare,window
from resident_review import review,choices


def run(test):
    panel=prepare()
    rows=[]
    for r,setting,mode,outputs in choices(test):
        with pool(panel,[mode],hold=setting) as issue:
            for j in range(3 if test=="cycle" else 2):
                x=window(issue,(r+j)%2,1500,[],0,outputs)
                rows.append(dict(x,mode=mode,round=r,test=test,setting=setting,position=j))
        print("completed",test,r,setting)
    emit(rows)
    review(rows)
    print("PASS balanced residency trials, fresh requests and all IDs")


if __name__=="__main__":
    run("hold")
