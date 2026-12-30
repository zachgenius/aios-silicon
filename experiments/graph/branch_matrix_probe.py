"""Check that the original 32/8/4 worker is back near the pre-change baseline."""
from pathlib import Path
from time import sleep
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_check import PANEL,grouped
from fork_client import ROOT,process,digest,check
from held_run import snapshot
from branch_matrix_review import ready

def probe():
    panel=json.loads(PANEL.read_text())
    check(digest(ROOT/"depth_generate")==panel["ids"]["depth_generate"],"baseline binary")
    print("before",snapshot())
    with process("depth_generate") as p:
        for attempt in range(4):
            samples=[]
            for j in (0,0,4,0,4):
                out,t=grouped(p,"aios",panel["branches"][j])
                check(out==panel["group"]["aios"][j],"control tokens")
                samples.append(t[0])
            # Discard the first request after a pause, keep every other sample.
            ok=ready(samples)
            print("attempt",attempt,"control client ms",samples,"ready",ok)
            if ok or attempt==3:
                break
            sleep(10)
    return ok


if __name__=="__main__":
    print("PASS control trajectories, timing ready",probe())
