"""E407. Verify backend tokens and record placement separately from timing."""
from pathlib import Path
import json
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_check import BASE,HERE,PANEL,worker,grouped,identities
from branch_meter_link import ROOT,check,digest,proof

BINARY=BASE/"peer_sampler"
STAMP=BASE/"sampler.json"


def inputs():
    panel=json.loads(PANEL.read_text())
    check(identities()==panel["ids"],"E403 drift")
    path=ROOT/"branch_pick_verified.json"
    pick=json.loads(path.read_text())
    check(pick["base"]==proof() and all(digest(ROOT/n)==h for n,h in pick["workers"].items()),
          "E406 drift")
    return panel,dict(pick=digest(path),binary=digest(BINARY),panel=digest(PANEL),
                      ggml=digest(Path("/opt/homebrew/opt/ggml/lib/libggml.dylib")))


def cases(panel,b):
    i=int(b==4)
    return [panel["branches"][j] for j in (i,i+4)]+[(ids,b,4) for _,ids,_ in panel["rows"][10:]]


def main():
    cmd=["xcrun","clang++","-std=c++20","-O3","-Wno-deprecated-declarations"]
    for lib in ("llama.cpp","ggml"):
        path=Path("/opt/homebrew/opt")/lib
        cmd+=["-I"+str(path/"include"),"-L"+str(path/"lib")]
    subprocess.run([*cmd,HERE/"peer_fork.cpp","-lllama","-lggml","-lggml-base","-o",BINARY],
                   check=True,timeout=90)
    print(subprocess.check_output(["otool","-L",BINARY],text=True))
    panel,stamp=inputs()
    print("pins",stamp)
    for b in (4,8):
        rows=cases(panel,b)
        with worker("default",b) as p:
            ref=[grouped(p,"default",x)[0] for x in rows]
        for mode in ("inspect","spare","backend"):
            with worker(mode,b,binary=BINARY) as p:
                for j,row in enumerate(rows[:1] if mode=="inspect" else rows):
                    check(grouped(p,mode,row)[0]==ref[j],"peer output "+mode)
            if mode=="inspect":
                log=(BASE/f"peer-inspect-{b}.log").read_text()
                ops=[s for s in log.splitlines() if s.startswith("argmax ")]
                print("placement",b,len(ops),sorted(set(ops)))
                check("using device MTL0 (Apple M3 Max)" in log and len(ops)==b*(1+rows[0][2])
                      and set(ops)=={"argmax MTL0 count=1 input=248320"},"argmax placement")
        print("verified",b,len(rows),"rank scores and tokens")
    STAMP.write_text(json.dumps(stamp,sort_keys=True)+"\n")
    print("PASS backend reference",digest(STAMP))


if __name__=="__main__":
    main()
