"""E403. Warm resident workers, sequential IPC. One outstanding request at a time."""
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_check import PANEL,identities,digest,worker,single,grouped,check
from peer_schedule import SINGLE,GROUP,schedule,FORKS,SHAPES
from held_run import snapshot


def main(kind="single"):
    panel=json.loads(PANEL.read_text())
    check(panel["ids"]==identities(),"worker drift")
    print("panel",kind,digest(PANEL))
    group=kind=="group"
    rows=panel["branches" if group else "rows"]
    labels=[f"{len(ids)}/{b}/{k}" for ids,b,k in rows] if group else [
        f"{len(ids)}+{len(gold)}" for _,ids,gold in rows]
    check(labels==list(FORKS)*2 if group else
          labels[:10]==[s for s in SHAPES for _ in range(2)] and len(labels)==18
          and all(s.endswith("+33") for s in labels[10:]),"panel shape")
    print("requests",labels)
    print("before",snapshot())

    def block(item):
        r,j,_=item
        return rows[j][1] if group else r//2

    count=0
    for session,items in groupby(schedule(kind),key=block):
        with ExitStack() as stack:
            modes=GROUP if group else SINGLE
            workers={key:stack.enter_context(worker(key,session if group else 0)) for key in modes}
            def issue(key,j):
                out,t=(grouped if group else single)(workers[key],key,rows[j])
                check(out==panel[kind][key][j],f"trajectory changed {key} {j}")
                return t
            # Warm both shapes per width or all five single-stream shapes.
            warm=[j for j in range(4) if rows[j][1]==session] if group else range(0,10,2)
            for key in modes:
                for j in warm:
                    issue(key,j)
            for r,j,key in items:
                t=issue(key,j)
                print("sample",json.dumps([r,j,key,t]))
                count+=1
        print("after",session,snapshot())
    print("PASS",kind,count,"timed requests with verified trajectories")


if __name__=="__main__":
    main()
