"""Exercise the emitted program and the independent FP64 control using stdlib only."""
import array
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

H = 8192
C = 3*H
M = 32*128*128
ROW = 4*(H+C+M)+8*8
GOLD = 8*(H+C+M)+8*4


def check(ok,message):
    if not ok:
        raise ValueError(message)


def check_row(raw,gold):
    # Native state is [channel,time] and [head,key,value]. The FP64 control
    # stores [time,channel] and [head,value,key].
    ids = struct.unpack_from("<8q",raw,ROW-64)
    check(ids==struct.unpack_from("<8I",gold,GOLD-32),"ordered expert disagreement")
    values = memoryview(raw)[:-64].cast("f")
    target = memoryview(gold)[:-32].cast("d")
    errors = []
    for start,n in ((0,H),(H,C),(H+C,M)):
        s = e = 0.
        for i in range(n):
            j = i if start==0 else ((i%3)*H+i//3 if start==H else
                (i//16384)*16384+(i%128)*128+(i//128)%128)
            ref = target[start+j]
            diff = values[start+i]-ref
            s += ref*ref
            e += diff*diff
        check(s>0 and math.isfinite(e) and math.sqrt(e/s)<1e-4,"state or residual drift")
        errors.append(math.sqrt(e/s))
    return ids,errors


def run(exe,mode,xs,reference):
    state = bytes(4*(C+M))
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen([exe,mode],cwd="/",stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        def call(t,state):
            p.stdin.write(xs[t]+state+xs[t+1]+xs[t+2])
            p.stdin.flush()
            result = p.stdout.read(3*ROW)
            check(len(result)==3*ROW,"incomplete response")
            return result
        try:
            a = call(0,state)
            last = a[2*ROW+4*H:3*ROW-64]
            b = call(3,last)
            check(call(0,state)==a,"reset")
            p.stdin.close()
            check(not p.stdout.read(1) and p.wait(timeout=30)==0,"worker")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            p.stdin.close()
            p.stdout.close()
            log.seek(0)
            report = log.read().decode()
            print(report.strip())
        count = 3 if mode=="gpu" else 0
        check(f"jobs=3 submissions={count} waits={count}" in report and
              (mode!="gpu" or "GPU Apple M3 Max" in report),"commands")
    result = a+b
    seen = set()
    for t in range(6):
        ids,errors = check_row(result[t*ROW:(t+1)*ROW],reference[t*GOLD:(t+1)*GOLD])
        seen.add(ids)
        print(mode,t,"IDs",*ids,"residual history state relative L2",*errors)
    check(len(seen)>=3,"insufficient route variation")


def main():
    check(sys.byteorder=="little" and sys.flags.no_site and sys.flags.isolated,"run with python3 -I -S")
    root = Path(Path("build/capture/route-chain").read_text().strip()).resolve()
    exe = root/"run"
    meta = json.loads((root/"manifest.json").read_text())
    check(len(meta["archives"])==60 and meta["dispatches"]==351 and
          [x["bytes"] for x in meta["inputs"]]==[4*H,4*C,4*M,4*H,4*H] and
          [x["bytes"] for x in meta["outputs"]]==[4*H,4*C,4*M,64]*3,"image contract")
    for i,sha in enumerate(meta["archives"]):
        check(hashlib.sha256((root/f"op{i}.archive").read_bytes()).hexdigest()==sha,"archive digest")
    print("binary",hashlib.sha256(exe.read_bytes()).hexdigest(),"archives",len(meta["archives"]))
    xs = [array.array("f",(.04*math.sin(.0143*i+.53*t)+.14*math.cos(.019*i-.7*t)
                          for i in range(H))).tobytes() for t in range(6)]
    with tempfile.TemporaryDirectory() as d:
        ref = Path(d)/"reference"
        subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off",
                        Path(__file__).with_name("route_reference.cpp"),"-o",ref],check=True,timeout=60)
        gold = subprocess.run([ref],input=b"".join(xs),stdout=subprocess.PIPE,check=True,timeout=120).stdout
    check(len(gold)==6*GOLD,"reference coverage")
    for mode in ("cpu","gpu"):
        run(exe,mode,xs,gold)
    print("PASS no site packages, six fresh steps across two calls, independent FP64 and reset")


if __name__=="__main__":
    main()
