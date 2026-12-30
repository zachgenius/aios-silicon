"""E408. Same eight roots per fixed prefix. Compare complete requests at depth."""
from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_sampler import inputs,STAMP,digest,check,grouped,worker,BINARY
from fork_client import process
from branch_matrix_probe import probe
from held_run import snapshot
from step_gap_order import SHAPES,ENGINES,schedule


def main():
    panel,stamp=inputs()
    check(json.loads(STAMP.read_text())==stamp,"sampler drift")
    print("proof",digest(STAMP))
    rev=int(os.getenv("BRANCH_REVERSE","0"))
    print("reverse",rev)
    if not probe():
        print("DEFERRED unstable E400 control")
        return
    print("BEGIN step gap")
    for i in ((1,0) if rev else (0,1)):
        ids,b,_=panel["branches"][4*i]
        check(len(ids)==32 and b==8,"prefix")
        print("prefix",i,ids)
        with worker("backend",b,binary=BINARY) as peer,process("branch_pick_generate") as test:
            def issue(n,k,m):
                return grouped(test if m=="aios" else peer,m,(ids[:n],b,k))
            gold={}
            for n,k in reversed(SHAPES):
                for m in ENGINES:
                    out=gold[n,k,m]=issue(n,k,m)[0]
                    full=gold[n,7 if n==8 else 4,m]
                    check(out==[[r,v,s[:k]] for r,v,s in full],"depth drift")
                tokens=lambda m:[(r,t) for r,_,t in gold[n,k,m]]
                check(tokens("aios")==tokens("backend"),"external drift")
            print("matched",i,len(SHAPES))
            for row in schedule(rev):
                if row[0]!=i:
                    continue
                _,r,n,k,m=row
                result,t=issue(n,k,m)
                check(result==gold[n,k,m],"response changed")
                print("trial",json.dumps([*row,t]))
        print("after",i,snapshot())
    print("PASS 144 matched requests")


if __name__=="__main__":
    main()
