"""E406. Interleave original and instrumented requests. Compare all output tokens."""
from pathlib import Path
import json
import os
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_meter_link import proof,ROOT,check,digest
from branch_matrix_probe import probe
from fork_client import process
from peer_check import PANEL,grouped
from held_run import snapshot


def main(parallel=False):
    base_name="branch_pick_generate" if parallel else "branch_width_generate"
    meter_name="pick_meter_generate" if parallel else "branch_meter_generate"
    print("control",proof(),"meter",digest(ROOT/meter_name))
    panel=json.loads(PANEL.read_text())
    rev=int(os.getenv("BRANCH_REVERSE","0"))
    print("reverse",rev)
    if not probe():
        print("DEFERRED unstable E400 control")
        return
    print("BEGIN measured run")
    for width in ((4,8) if rev else (8,4)):
        log=ROOT/"branch_meter.log"
        with process(base_name) as base,log.open("wb") as f,subprocess.Popen(
                [ROOT/meter_name],cwd="/",stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,stderr=f) as test:
            try:
                for triplet in range(9):
                    j=(0 if width==8 else 1)+4*((triplet+rev)%2)
                    for part in range(3):
                        times={}
                        for name,p in ((("base",base),("test",test)) if (triplet+part+rev)%2 else
                                       (("test",test),("base",base))):
                            out,t=grouped(p,"aios",panel["branches"][j])
                            check(out==panel["group"]["aios"][j],"token drift")
                            times[name]=t
                        print("trial",json.dumps([width,triplet,part,j,times["base"],times["test"]]))
            finally:
                test.stdin.close()
                rc=test.wait(timeout=60)
                print(log.read_text().strip())
                check(rc==0,"meter exit")
        print("after",width,snapshot())
    print("PASS 54 pairs including six warmups")


if __name__=="__main__":
    main()
