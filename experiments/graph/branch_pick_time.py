"""E406. Compare unchanged width worker, parallel selection and llama.cpp."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_meter_link import proof
from branch_matrix_probe import probe
from fork_client import process,check
from peer_check import PANEL,worker,grouped,identities
from held_run import snapshot

from branch_pick_order import MODES,schedule


def main():
    print("proof",proof())
    panel=json.loads(PANEL.read_text())
    check(panel["ids"]==identities(),"drift")
    rev=int(os.getenv("BRANCH_REVERSE","0"))
    print("reverse",rev)
    if not probe():
        print("DEFERRED unstable E400 control")
        return
    print("BEGIN selection")
    for b,i in ([(4,1),(8,0)] if rev else [(8,0),(4,1)]):
        rows=[panel["branches"][j] for j in (i,i+4)]+[(x,b,4) for _,x,_ in panel["rows"][10:]]
        with ExitStack() as stack:
            procs={m:stack.enter_context(worker(m,b) if m=="default" else process(m+"_generate"))
                   for m in MODES}
            def issue(j,m):
                return grouped(procs[m],"default" if m=="default" else "aios",rows[j])
            gold={}
            for j in range(10):
                for m in MODES:
                    gold[j,m]=issue(j,m)[0]
                ref=gold[j,"branch_width"]
                check(gold[j,"branch_pick"]==ref,"selection changed")
                ids=lambda v:[(x,s) for x,_,s in v]
                check(ids(ref)==ids(gold[j,"default"]),"external drift")
            for r,j,m in schedule(rev):
                out,t=issue(j,m)
                check(out==gold[j,m],"trajectory changed")
                print("trial",json.dumps([b,r,j,m,t]))
        print("after",b,snapshot())
    print("PASS 180 exact timed trajectories")


if __name__=="__main__":
    main()
