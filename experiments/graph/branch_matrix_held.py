"""E404. Test branch width invariance and restarts on independent held-out prefixes."""
from contextlib import ExitStack
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_matrix_link import MODES
from fork_client import ROOT,ask,process,check,digest
from peer_check import PANEL


def main():
    proof=json.loads((ROOT/"branch_matrix_verified.json").read_text())
    panel=json.loads(PANEL.read_text())
    check(digest(PANEL)==proof["panel"] and all(digest(ROOT/f)==h for f,h in proof["proof"].items())
          and digest(ROOT/"depth_generate")==panel["ids"]["depth_generate"],"unverified worker")
    held=panel["rows"][10:]
    check(len(held)==8 and all(len(row[1])+8*4<=64 for row in held),"held-out extent")
    with ExitStack() as stack:
        workers={m:stack.enter_context(process(m+"_generate")) for m in ("depth",*MODES)}
        for i,(_,ids,gold) in enumerate(held):
            results={}
            for m,p in workers.items():
                narrow=ask(p,ids,4,4)[0]
                wide=ask(p,ids,8,4)[0]
                check(narrow==wide[:4],"row changed with width")
                check(ask(p,ids,4,4)[0]==narrow,"width reset")
                results[m]=wide
            ref=results["depth"]
            check([ref[0][0],*ref[0][2]]==gold[:5],"single-stream greedy mismatch")
            for m in MODES:
                check(ref==results[m],f"held-out divergence {m} {i} {results[m]} vs {ref}")
            print("held",i,"prefix",len(ids),"roots",[r for r,_,_ in ref])
    print("PASS 8 held-out prompts, 64 roots and 256 suffix IDs, width 4/8/4")


if __name__=="__main__":
    main()
