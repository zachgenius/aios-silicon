"""E405. Fix the prompt and sweep depth against the E403 shared-prefix client."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_check import PANEL,identities,grouped,worker
from fork_client import process,digest,ROOT,check
from branch_matrix_probe import probe
from branch_width_link import verify
from held_run import snapshot
from branch_width_curve_review import schedule,report


def main(parallel=False):
    proof=json.loads((ROOT/"branch_width_verified.json").read_text())
    panel=json.loads(PANEL.read_text())
    check(proof["base"]==verify() and panel["ids"]==identities() and
          all(digest(ROOT/f)==h for f,h in proof["workers"].items()),"proof drift")
    print("proof",digest(ROOT/"branch_width_verified.json"))
    name="branch_width_generate"
    if parallel:
        p=ROOT/"branch_pick_verified.json"
        pick=json.loads(p.read_text())
        check(pick["base"]==digest(ROOT/"branch_width_verified.json") and
              all(digest(ROOT/f)==h for f,h in pick["workers"].items()),"selector drift")
        print("selector proof",digest(p))
        name="branch_pick_generate"
    if not probe():
        print("DEFERRED unstable E400 control")
        return
    print("BEGIN depth sweep")
    rows=[]
    for b,i in ((8,0),(4,1)):
        with process(name) as native,worker("default",b) as external:
            def issue(j,k,m):
                ids,width,limit=panel["branches"][j]
                check(width==b and k<=limit,"shape")
                ref=panel["group"][m][j]
                out,t=grouped(native if m=="aios" else external,m,(ids,b,k))
                check(out==[[r,s,y[:k]] for r,s,y in ref],"root, score or token drift")
                return t
            for m in ("aios","default"):
                issue(i,1,m)
                issue(i,32//b,m)
            for j,k,r,m in schedule(b):
                row=[j,k,r,m,issue(j,k,m)]
                rows.append(row)
                print("sample",json.dumps(row))
        print("after",b,snapshot())
    report(rows)


if __name__=="__main__":
    main()
