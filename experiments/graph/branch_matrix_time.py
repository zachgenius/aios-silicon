"""Matched branch compilation comparison. Workers stay resident, requests run serially."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_matrix_review import ENGINES,schedule,report
from peer_check import identities,PANEL,worker,grouped,digest
from fork_client import ROOT,check,process
from held_run import snapshot
from branch_matrix_probe import probe


def main():
    proof=ROOT/"branch_matrix_verified.json"
    audit=json.loads(proof.read_text())
    panel=json.loads(PANEL.read_text())
    check(digest(PANEL)==audit["panel"] and identities()==panel["ids"],"E403 drift")
    check(all(digest(ROOT/name)==h for name,h in audit["proof"].items()),"E404 drift")
    print("verified",digest(proof),"panel",digest(PANEL))
    reverse=int(os.getenv("BRANCH_REVERSE","0"))
    check(reverse in (0,1),"order")
    print("reverse",reverse)
    if not probe():
        print("DEFERRED unstable E400 control. No matched trials run.")
        return
    print("BEGIN matched run")
    print("before",snapshot())
    rows=[]
    for width in (4,8):
        with ExitStack() as stack:
            procs={m:stack.enter_context(worker(m,width) if m=="default" else process(m+"_generate"))
                   for m in ENGINES}
            def issue(j,m):
                ids,b,k=panel["branches"][j%8]
                check(b==width,"width")
                levels=1 if j>=8 else k
                values,t=grouped(procs[m],"default" if m=="default" else "aios",(ids,b,levels))
                engine="default" if m=="default" else "aios"
                gold=[[r,s,tokens[:levels]] for r,s,tokens in panel["group"][engine][j%8]]
                check(values==gold,f"trajectory {m} {j}")
                return t
            for m in ENGINES:
                for j in ((1,9,2,10) if width==4 else (0,8,3)):
                    issue(j,m)
            for r,j,m in schedule(width,reverse):
                row=[r,j,m,issue(j,m)]
                rows.append(row)
                print("sample",json.dumps(row))
        print("after",width,snapshot())
    report(rows,reverse)
    print("PASS",len(rows),"timed requests with exact tokens and verified root scores")


if __name__=="__main__":
    main()
