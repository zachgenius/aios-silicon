"""E403. Remove shared setup with paired one-level and deep branch requests."""
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_check import PANEL,identities,digest,worker,grouped,check
from peer_schedule import GROUP,schedule
from held_run import snapshot


def main():
    panel=json.loads(PANEL.read_text())
    check(panel["ids"]==identities(),"worker drift")
    print("panel depth",digest(PANEL))
    print("before",snapshot())
    count=0
    for width,items in groupby(schedule("depth"),key=lambda x:panel["branches"][x[1]%8][1]):
        with ExitStack() as stack:
            procs={m:stack.enter_context(worker(m,width)) for m in GROUP}
            def issue(j,m):
                ids,b,k=panel["branches"][j%8]
                check(k>1 and b==width,"baseline")
                levels=k if j<8 else 1
                gold=[[r,s,t[:levels]] for r,s,t in panel["group"][m][j%8]]
                values,t=grouped(procs[m],m,(ids,b,levels))
                check(values==gold,"prefix truncation")
                return t
            for m in GROUP:
                for i in ((0,8) if width==8 else (1,9,2,10)):
                    issue(i,m)
            for r,j,m in items:
                print("sample",json.dumps([r,j,m,issue(j,m)]))
                count+=1
        print("after",width,snapshot())
    print("PASS depth",count,"timed requests with verified trajectories")


if __name__=="__main__":
    main()
