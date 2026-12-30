"""E392. Compare full requests with a fixed idle period before every response."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from resident_latency import emit,pool,prepare,window
from resident_review import blocks,review


if __name__=="__main__":
    panel=prepare(external=True)
    rows=[]
    for r,mode,delays in blocks():
        with pool(panel,[mode]) as issue:
            # Different prefix on the next request. Both are timed from submission
            # by the client, so the imposed delay is never counted in latency.
            for d in delays:
                delay=d or 875
                x=window(issue,r%2,delay,[],0,33,repeat_delay=875)
                rows.append(dict(x,mode=mode,round=r,test="paced"))
        print("finished paced block",r,mode)
    emit(rows)
    review(rows)
    print("PASS isolated paced engines, full generation and greedy IDs")
