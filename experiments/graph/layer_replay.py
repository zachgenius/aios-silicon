"""E323. Matched diagnostic replay of the existing archived GPU kernels."""
from pathlib import Path
import random
import subprocess
import tempfile
import numpy as np
from layer_plan import load_plan,describe,check,digest
from continuation import CONTROL
from cost_review import active,logits
from test_window import prompt,record

MODES = ((0,0),(1,0),(2,0),(2,1),(2,2))


def orders():
    group = list(MODES)
    rng = random.Random(323)
    for r in range(-1,6):
        if r>=0:
            if r%2:
                group.reverse()
            else:
                rng.shuffle(group)
        for m,p in group:
            yield r,m,p


def wire(meta,memory):
    head = record(prompt(4096),32)
    check(digest(head)==CONTROL,"control")
    plans = describe(meta,memory,4096)
    dense = {p["call"]:p for p in meta["prefill"]["dense"]}
    b = meta["binding"]
    count = len(plans["tile"])
    words = [count]
    for name in ("tile","layer","product"):
        for t,i in plans[name]:
            k = n = b["heads"]*b["dim"]
            if i in dense:
                k,n = dense[i]["k"],dense[i]["cols"]
            words.extend((t,i,k*b["tile"],n*b["tile"]))
        print("order",name,count,digest(np.array(plans[name],"<u4").tobytes()))
    for _,m,p in orders():
        words.extend((m,p))
    return head+np.array(words,"<u4").tobytes()


def samples(rows):
    refs = [p[1:] for p in rows if p[0]=="reference"]
    check(len(refs)==1 and refs[0][1]==active and len(bytes.fromhex(refs[0][0]))==32,"state reference")
    check([p[1:] for p in rows if p[0]=="exact"]==
          [[str(i),"1757",refs[0][0]] for i in range(3)],"kernel results")
    check([p[1:] for p in rows if p[0]=="unchanged"]==[[active]],"state after replay")
    check([p[1:] for p in rows if p[0]=="scores"]==[[logits]],"logits")
    out = {}
    lines = [p for p in rows if p[0]=="sample"]
    for p,key in zip(lines,orders(),strict=True):
        check(tuple(map(int,p[1:4]))==key,"schedule order")
        gpu,wall = map(float,p[4:])
        check(0<gpu<=wall<1550,"clocks or overload")
        if key[0]>=0:
            out[key] = gpu
    return out


def main():
    root,meta,memory = load_plan()
    payload = wire(meta,memory)
    with tempfile.TemporaryDirectory(dir="build/isa") as d:
        exe = Path(d)/"probe"
        subprocess.run(["xcrun","clang++","-std=c++20","-fobjc-arc","-O2","-ffp-contract=off",
                        "-Wl,-dead_strip","-framework","Foundation","-framework","Metal","-iquote",root,
                        Path(__file__).with_suffix(".mm"),"-o",exe],check=True,timeout=120)
        print("probe",digest(exe.read_bytes()),"input",digest(payload))
        p = subprocess.run([exe,root],input=payload,capture_output=True,timeout=180)
    log = p.stderr.decode()
    print(log,end="")
    check(not p.returncode and "GPU Apple M3 Max" in log and "paired=1" in log,"GPU replay")
    check(len(p.stdout)==32*151936*4 and digest(p.stdout)==logits,"capture changed score rows")
    log+="scores "+logits+"\n"
    print("scores",logits)
    samples([line.split() for line in log.splitlines() if line])
    print("PASS all projection and attention results, active KV, 32 score rows and paired replay")


if __name__=="__main__":
    main()
