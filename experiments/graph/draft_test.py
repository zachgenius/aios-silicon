"""E366. Validate native candidate projection against uncached reference scores."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from draft_rules import MODES,PRIMARY
from hybrid_replay import check

BASE = Path("build/capture")
PANEL = Path((BASE/"draft-panel").read_text().strip())
ROOT = Path((BASE/"draft-head").read_text().strip())
EXE = ROOT/"head"
ALL = len(MODES)


def load():
    check(sys.flags.isolated and sys.flags.no_site,"use isolated Python")
    raw = (PANEL/"panel.json").read_bytes()
    meta = json.loads(raw)
    states = (PANEL/"states.bin").read_bytes()
    check([tuple(m) for m in meta["modes"]]==MODES and
          sha256(raw).hexdigest()==(ROOT/"panel.sha256").read_text() and
          sha256(states).hexdigest()==meta["states"],"fixture drift")
    print("panel",sha256(raw).hexdigest(),"host",sha256(EXE.read_bytes()).hexdigest())
    step = 4*meta["shape"][1]
    check(len(meta["cases"])==24 and len(states)==24*32*step,"vectors")
    for i,c in enumerate(meta["cases"]):
        rows = []
        for j in range(32):
            ids = c["ids"]+c["goal"][:j+1]
            start = (32*i+j)*step
            rows.append(struct.pack(f"<I{len(ids)}I",len(ids),*ids)+states[start:start+step])
        c["wire"] = b"".join(rows)
    return meta


def invoke(wire,error=None):
    p = subprocess.run([EXE],input=wire,cwd="/",capture_output=True,timeout=240)
    if error:
        check(p.returncode==1 and error in p.stderr.decode(),"expected "+error)
        return
    print(p.stderr.decode().strip())
    check(p.returncode==0,"draft head")
    return p.stdout.decode().splitlines()


def run(rows):
    check(0<len(rows)<=64,"request cap")
    lines = invoke(b"".join(struct.pack("<II",32,m)+c["wire"] for c,m in rows))
    times = []
    for line,(c,m) in zip(lines,rows,strict=True):
        ms,*values = line.split()
        picks = list(map(int,values))
        ref = sum(c["picks"],[]) if m==ALL else c["picks"][m]
        check(float(ms)>0 and len(picks)==len(ref),"response")
        for j,(a,b) in enumerate(zip(picks,ref,strict=True)):
            check(a==b,f'{c["name"]} mode {m} row {j} GPU {a} reference {b}')
        times.append(float(ms)/32)
    return times


def path(c,m):
    j = 1
    route = ""
    # Every visited guess consumes all preceding committed rows, even
    # if the last pair skipped a vocabulary lookup.
    last = 0
    while j+1<len(c["goal"]):
        last = j
        step = 1+int(c["picks"][m][j-1]==c["goal"][j])
        route += str(step)
        j += step
    return route+"s"*(len(c["goal"])-j),len(c["ids"])+last-1


def main():
    meta = load()
    cases = meta["cases"]
    run([(c,ALL) for c in cases])
    for c in cases:
        if "path" in c:
            check(path(c,ALL-1)[0]==c["path"],"E363 route")
        print(c["panel"],c["name"],"hit counts",[path(c,m)[0].count("2") for m in range(ALL)],
              "primary",path(c,MODES.index(PRIMARY))[0],"full",path(c,ALL-1)[0])
    v,w = meta["shape"]
    zero = struct.pack("<II65I",1,ALL,64,*([v-1,0]*32))+bytes(w*4)
    tie, = invoke(zero)
    check(tie.split()[1:]==["0"]*ALL,"duplicate history tie")
    valid = struct.pack("<II",1,ALL)
    for packet,reason in [(struct.pack("<II",33,0),"request bounds"),
                          (struct.pack("<II",1,ALL+1),"request bounds"),
                          (valid+struct.pack("<I",65),"history length"),
                          (valid+struct.pack("<II",1,v),"token range"),
                          (valid+struct.pack("<II",1,0),"draft vector"),
                          (valid+struct.pack("<II",1,0)+struct.pack("<f",float("nan"))*w,"nonfinite")]:
        invoke(packet,reason)
    print("PASS 4608 exact native draft selections, full-history tie, six input guards")


if __name__=="__main__":
    main()
