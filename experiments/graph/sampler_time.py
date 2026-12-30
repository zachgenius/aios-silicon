"""E407. Matched resident calls after independent output and placement checks."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_sampler import BINARY,STAMP,inputs,cases,digest,check,grouped,worker
from sampler_order import MODES,schedule
from branch_matrix_probe import probe
from held_run import snapshot
from fork_client import process


def measure(b,rows,rev):
    with ExitStack() as stack:
        clients={m:stack.enter_context(process("branch_pick_generate") if m=="aios" else
                 worker(m,b,binary=None if m=="default" else BINARY)) for m in MODES}
        def issue(j,m):
            return grouped(clients[m],m,rows[j])
        gold={}
        for j in range(len(rows)):
            for m in MODES:
                gold[j,m]=issue(j,m)[0]
            ref=gold[j,"default"]
            check(gold[j,"spare"]==gold[j,"backend"]==ref,"peer drift")
            ids=lambda v:[(r,t) for r,_,t in v]
            check(ids(gold[j,"aios"])==ids(ref),"trajectory drift")
        print("verified",b,len(rows),"matched")
        for r,j,m in schedule(rev,len(rows)):
            out,t=issue(j,m)
            check(out==gold[j,m],"response changed")
            print("trial",json.dumps([b,r,j,m,t]))
    print("after",b,snapshot())


def main():
    panel,stamp=inputs()
    check(json.loads(STAMP.read_text())==stamp,"placement proof")
    print("proof",digest(STAMP))
    rev=int(os.getenv("BRANCH_REVERSE","0"))
    print("reverse",rev)
    if not probe():
        print("DEFERRED unstable E400 control")
        return
    print("BEGIN sampler")
    for b in ((4,8) if rev else (8,4)):
        measure(b,cases(panel,b),rev)
    print("PASS 320 matched calls")


if __name__=="__main__":
    main()
