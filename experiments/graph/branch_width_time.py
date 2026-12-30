"""E405. Compare the linked worker on eight prompts excluded from width selection."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_width_review import WIDTHS,modes,schedule,report
from branch_width_link import verify
from branch_matrix_probe import probe
from peer_check import PANEL,identities,worker,grouped
from fork_client import ROOT,check,process,digest
from held_run import snapshot


def main():
    print("verified E404",verify(),"panel",digest(PANEL))
    panel=json.loads(PANEL.read_text())
    check(panel["ids"]==identities(),"E403 drift")
    held=panel["rows"][10:]
    check(len(held)==8 and all(0<len(ids)<=32 for _,ids,_ in held),"held extent")
    reverse=int(os.getenv("BRANCH_REVERSE","0"))
    check(reverse in (0,1),"order")
    print("reverse",reverse)
    if not probe():
        print("DEFERRED E400 control")
        return
    print("BEGIN held run")
    print("before",snapshot())
    rows=[]
    for b in WIDTHS:
        with ExitStack() as stack:
            procs={m:stack.enter_context(worker(m,b) if m=="default" else process(m+"_generate"))
                   for m in modes(b)}
            def issue(i,m):
                return grouped(procs[m],"default" if m=="default" else "aios",(held[i][1],b,4))
            # Validate all trajectories before measuring. Compare IDs across runtimes,
            # then require each worker to reproduce its own exact scores as well.
            gold={}
            for i,(_,ids,single) in enumerate(held):
                for m in procs:
                    gold[i,m]=issue(i,m)[0]
                ref=gold[i,"depth"]
                check([ref[0][0],*ref[0][2]]==single[:5],"greedy path")
                check(all(gold[i,m]==ref for m in modes(b)[:3]),"AIOS mismatch")
                tokens=lambda v:[(r,t) for r,_,t in v]
                exact=tokens(ref)==tokens(gold[i,"default"])
                print("verified",b,i,len(ids),"llama exact",exact)
                check(exact,"external trajectory mismatch")
            for _,r,i,m in schedule(b,reverse):
                out,t=issue(i,m)
                check(out==gold[i,m],"trajectory changed")
                row=[b,r,i,m,t]
                rows.append(row)
                print("sample",json.dumps(row))
        print("after",b,snapshot())
    report(rows,reverse)


if __name__=="__main__":
    main()
