"""E407. Pair the first and final depths on a fresh fixed prefix per case."""
from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_sampler import inputs,STAMP,digest,check,grouped,worker,BINARY
from sampler_boundary import cases
from sampler_order import deep_order
from fork_client import process
from branch_matrix_probe import probe
from held_run import snapshot


def main():
    _,stamp=inputs()
    check(json.loads(STAMP.read_text())==stamp,"sampler drift")
    print("proof",digest(STAMP))
    rev=int(os.getenv("BRANCH_REVERSE","0"))
    print("reverse",rev)
    if not probe():
        print("DEFERRED unstable E400 control")
        return
    print("BEGIN depth pairs")
    for b in ((4,8) if rev else (8,4)):
        rows=cases(b)
        print("inputs",b,json.dumps(rows))
        with worker("backend",b,binary=BINARY) as peer,process("branch_pick_generate") as test:
            def issue(j,k,m):
                return grouped(test if m=="aios" else peer,m,(rows[j][0],b,k))
            gold={}
            for j,(_,_,limit) in enumerate(rows):
                for k in (limit,1):
                    a=gold[j,k,"aios"]=issue(j,k,"aios")[0]
                    z=gold[j,k,"backend"]=issue(j,k,"backend")[0]
                    ids=lambda v:[(r,t) for r,_,t in v]
                    check(ids(a)==ids(z),"agreement")
                    for m in ("aios","backend"):
                        check(ids(gold[j,k,m])==[(r,t[:k]) for r,_,t in gold[j,limit,m]],"prefix")
            for r,j,k,m in deep_order(b,rev):
                result,t=issue(j,k,m)
                check(result==gold[j,k,m],"response changed")
                print("trial",json.dumps([b,r,j,k,m,t]))
        print("after",b,snapshot())
    print("PASS 128 depth calls")


if __name__=="__main__":
    main()
