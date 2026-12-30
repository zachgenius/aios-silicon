"""E409 warm matched comparisons against E408. One outstanding request."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_check import LIVE,STAMP,pins,process,ask,PANEL,digest,check
from panel_check import PROOF,pins as control
from one_order import SHAPES,MODES,widths,schedule
from branch_matrix_probe import probe
from held_run import snapshot


def verify():
    data=json.loads(STAMP.read_text())
    check(data["files"]==pins() and json.loads(PROOF.read_text())["workers"]==control(),"image drift")
    print("proof",digest(STAMP),digest(PROOF))
    return data["fresh"]


def main():
    fresh=verify()
    panel=json.loads(PANEL.read_text())
    rev=int(os.getenv("BRANCH_REVERSE","0"))
    print("reverse",rev)
    if not probe():
        print("DEFERRED unstable E400 control")
        return
    print("BEGIN one")
    for b in widths(rev):
        rows={}
        for n,k in SHAPES[b]:
            for j in (0,1):
                ids=panel["branches"][4*j][0]+panel["branches"][4*(1-j)][0]
                if n==b:ids=fresh[(4 if b==8 else 0)+j][0]
                check(len(ids)>=n and n+b*k<=64,"extent")
                rows[j,n,k]=(ids[:n],b,k)
        print("inputs",b,json.dumps(list(rows.values())))
        with ExitStack() as stack:
            clients={m:stack.enter_context(process(LIVE if m=="one" else "panel_generate")) for m in MODES}
            gold={}
            for key,row in rows.items():
                x,y=[ask(clients[m],*row)[0] for m in MODES]
                check(x==y,"control response")
                gold[key]=x
            for r,j,n,k,m in schedule(b,rev):
                out,t,_=ask(clients[m],*rows[j,n,k])
                check(out==gold[j,n,k],"response drift")
                print("sample",json.dumps([b,r,j,n,k,m,t]))
        print("after",b,snapshot())
    print("PASS 160 paired calls")


if __name__=="__main__":
    main()
