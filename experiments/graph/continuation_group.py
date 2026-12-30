"""E320. Cross-check the earlier grouped verifier against E319 before each timing panel."""
from continuation import fixtures,cases,scores,record,digest,check,image,cache
from pair_time import snapshot
from speculate import build,BASE,ENV
from pathlib import Path
import json
import subprocess
import tempfile
import numpy as np


def measure(exe,wide,name,ids,k):
    raw,expected = scores(wide,ids,k)
    row = 151936*4
    state = cache(wide,record(ids,k),(len(ids)+k-1)*229376)
    feedback = digest(raw[row:])
    print("fixture",name,k,digest(record(ids,k)),digest(raw),state,
          digest(np.array(expected,"<u4").tobytes()),feedback)
    # The first selection is known to all modes. The remaining IDs are only
    # available for equality checks and the explicitly marked oracle modes.
    wire = np.array([len(ids),k,*ids,*expected],"<u4").tobytes()
    def execute(mode,output):
        p = subprocess.run([exe,BASE,mode],input=wire,stdout=output,stderr=subprocess.PIPE,
                           env=dict(ENV,AIOS_TAIL="auto"),timeout=180)
        log = p.stderr.decode()
        check(not p.returncode and "Apple M3 Max" in log and "policy=native" in log,log[-900:])
        for line in log.splitlines():
            if line.startswith(("prime ","bytes ")):
                print(mode,line)
        return log,p.stdout
    with tempfile.TemporaryFile(dir="build/isa") as f:
        log,_ = execute("scores",f)
        check([s for s in log.splitlines() if s.startswith("state ")]==
              [f"state {m} {state}" for m in (0,4,8,12,14,18)],"KV drift")
        f.seek(0)
        for mode in (0,4,8,12,14,18):
            part = f.read((k-1)*row)
            check(len(part)==(k-1)*row and digest(part)==feedback,f"feedback score drift {mode}")
        check(not f.read(1),"trailing rows")
    print("exact",name,k,"six schedules",6*(k-1),"feedback rows and active KV")
    _,out = execute("time",subprocess.PIPE)
    seen = set()
    for line in out.decode().splitlines():
        op,r,*v = line.split()
        r = int(r)
        if op=="trial":
            check(v[:2]==["1","0"] and list(map(int,v[5:]))==expected[1:],"serial")
            m = 0
            wall,gpu = map(float,v[2:4])
            jobs,used,offers,kept = 1,k-1,0,0
        else:
            check(op=="verify" and len(v)==7,"verifier")
            m = int(v[0])
            wall,gpu = map(float,v[1:3])
            jobs,used,offers,kept = map(int,v[3:])
            check(m in (4,8,12,14,18) and 0<jobs<=k-1 and used==jobs+offers<=64
                  and 0<=kept<=offers and jobs+kept==k-1,"budget")
            if m>10:
                check(kept==offers and jobs==(k-2)//(m-10)+1,"oracle work")
        check(0<gpu<=wall and wall<20*(k-1) and (r,m) not in seen,"clock or duplicate")
        seen.add((r,m))
        print("feedback",name,k,r,m,wall,gpu,jobs,used,offers,kept)
    check(seen=={(r,m) for r in range(-1,4) for m in (0,4,8,12,14,18)},"coverage")


if __name__=="__main__":
    snapshot()
    data = fixtures()
    wide,meta = image("wide")
    check(json.loads((BASE/"manifest.json").read_text())["weights_sha256"]==meta["weights_sha256"],"weights")
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        exe = build(Path(tmp),"continuation_verify")
        for name,k in sorted(cases(data),key=lambda p:len(data[p[0]])):
            measure(exe,wide,name,data[name],k)
    print("PASS paired schedules, every committed score, KV bytes, histories and feedback budgets")
    snapshot()
