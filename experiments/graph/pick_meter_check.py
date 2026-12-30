"""Exercise all three counter modes even when timing comparisons are deferred."""
from pathlib import Path
import json
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pick_meter_link import verify,ROOT,digest,check
from branch_pick_review import check_stage
from peer_check import PANEL,grouped


def main():
    verify()
    panel=json.loads(PANEL.read_text())
    exe=ROOT/"pick_meter_generate"
    print("meter",digest(exe))
    for b,j in ((4,1),(8,0)):
        with subprocess.Popen([exe],cwd="/",stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as p:
            times=[]
            for _ in range(3):
                out,t=grouped(p,"aios",panel["branches"][j])
                check(out==panel["group"]["aios"][j],"instrumented tokens")
                times.append(t[2])
            p.stdin.close()
            log=p.stderr.read().decode()
            check(p.wait(timeout=60)==0 and "jobs=3 submissions=3 waits=3" in log,"counter jobs")
        stages=[s.split()[1:] for s in log.splitlines() if s.startswith("level ")]
        for i,(stage,gpu) in enumerate(zip(stages,times,strict=True)):
            check_stage(stage,i,b,gpu)
            print("verified",b,"roots",stage[2],"passes")
    print("PASS instrumented tokens and timestamp accounting only")


if __name__=="__main__":
    main()
