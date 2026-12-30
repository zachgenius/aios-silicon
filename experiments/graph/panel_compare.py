"""E408. Compare unmetered Metal programs and the E407 backend client."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from panel_check import PROOF,pins
from panel_order import ENGINES,groups,depths,schedule
from peer_sampler import inputs,STAMP,digest,check,grouped,worker,BINARY
from branch_matrix_probe import probe
from fork_client import process
from held_run import snapshot


def main():
    panel,stamp=inputs()
    check(stamp==json.loads(STAMP.read_text()),"backend drift")
    proof=json.loads(PROOF.read_text())
    check(proof["workers"]==pins(),"panel drift")
    print("proof",digest(PROOF),"backend",digest(STAMP))
    cases={"fresh":proof["fresh"],"fixed":[panel["branches"][i] for i in (0,4)],
           "held":[(ids,8,4) for _,ids,_ in panel["rows"][10:]]}
    rev=int(os.getenv("BRANCH_REVERSE","0"))
    print("reverse",rev)
    if not probe():
        print("DEFERRED unstable E400 control")
        return
    print("BEGIN panel")
    for group in groups(rev):
        rows=cases[group]
        n,ks=depths(group)
        check(len(rows)==n and all(b==8 and k==max(ks) for _,b,k in rows),"shape")
        with ExitStack() as stack:
            clients={m:stack.enter_context(worker(m,8,binary=BINARY) if m=="backend" else
                     process(m+"_generate")) for m in ENGINES}
            def issue(j,k,m):
                return grouped(clients[m],"backend" if m=="backend" else "aios",(rows[j][0],8,k))
            gold={}
            for j in range(n):
                for k in reversed(ks):
                    for m in ENGINES:
                        out=gold[j,k,m]=issue(j,k,m)[0]
                        check(out==[[r,v,t[:k]] for r,v,t in gold[j,max(ks),m]],"prefix")
                    check(gold[j,k,"panel"]==gold[j,k,"branch_pick"],"packed response")
                    ids=lambda m:[(r,t) for r,_,t in gold[j,k,m]]
                    check(ids("panel")==ids("backend"),"peer divergence")
            print("matched",group,len(gold))
            for r,j,k,m in schedule(group,rev):
                got,t=issue(j,k,m)
                check(got==gold[j,k,m],"replay drift")
                print("trial",json.dumps([group,r,j,k,m,t]))
        print("after",group,snapshot())
    print("PASS 180 matched panel calls")


if __name__=="__main__":
    main()
