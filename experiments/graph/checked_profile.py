"""Differential GPU timings on the frozen E443 Qwen3 graph, without changing it."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import math
import os
import re
from statistics import median
import struct
import subprocess
import sys

from ir import check

GRAPH="e36d4cdbd0b2e5bb0fdb444167dd480dbc815cd7cafb06e4d48a9ddc096e9589"
SIMD="c3483f745be6948a30bb6c492b71fbd98eafbdfe984d4b998703d36ac9432926"
NAMES=["width1024","width2048","width3072","vocabulary","attention","other"]


def groups(root):
    # IDs describe only this reviewed probe. Kernel 8 serves the head as well.
    src=(root/"graph.inc").read_bytes()
    # E446 records the prompt cut alongside the unchanged step schedule.
    print("image graph",hashlib.sha256(src).hexdigest())
    ordered=hashlib.sha256(src).hexdigest()==SIMD
    check(ordered or hashlib.sha256(src.replace(b"#define AIOS_PROMPT_CALLS 1750\n",b"",1)).hexdigest()==GRAPH,
          "expected E443 Qwen3 graph")
    specs=re.findall(rb"\{(\d+),(\d+),(\d+),(\d+),\{([\d,]+)\}\}",src)
    check(len(specs)==1776 and specs[-1][:2]==(b"8",b"151936"),"unexpected schedule")
    tags=[]
    for i,(k,_,argc,_,raw) in enumerate(specs):
        offsets=list(map(int,raw.split(b",")))
        # Stores consume position and row only. Repeating the same store is idempotent.
        check(offsets[4] not in offsets[:int(argc)],"aliased output")
        tag={8:1,31:2,33:3}.get(int(k),5 if 25<=int(k)<=30 else 6)
        tags.append(4 if i==len(specs)-1 else tag)
    print("graph",SIMD if ordered else GRAPH,"dispatches",{n:tags.count(i+1) for i,n in enumerate(NAMES)})
    return tags


def probe(root,dst):
    tags=groups(root)
    report=json.loads((root/"verification.json").read_text())
    payload=(root/"sample.bin").read_bytes()
    check(len(payload)==64*16 and hashlib.sha256(payload).hexdigest()==report["request_sha256"],"sample")
    width=json.loads((root/"manifest.json").read_text())["outputs"][0]["bytes"]
    for f in root.iterdir():
        if f.suffix in (".metallib",".archive") or f.name=="data.bin":
            os.link(f,dst/f.name)
    (dst/"groups.inc").write_text("constexpr unsigned char groupTag[]={"+",".join(map(str,tags))+"};\n")
    for binary in ("control","probe"):
        flags=["-DAIOS_GROUP_PROBE"] if binary=="probe" else []
        subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                        "-framework","Metal","-framework","Foundation","-iquote",root,"-iquote",dst,
                        "-DAIOS_FORWARD_METER",*flags,Path(__file__).with_name("run.mm"),"-o",dst/binary],check=True)

    def measure(codes=None):
        data=payload if codes is None else b"".join(payload[16*i:16*i+16]+bytes([k]) for i,k in enumerate(codes))
        p=subprocess.run([dst/("control" if codes is None else "probe"),"gpu"],input=data,
                         capture_output=True,check=True,timeout=120)
        check(len(p.stdout)==64*(width+16) and b"jobs=64 submissions=64 waits=64" in p.stderr,"size")
        scores=hashlib.sha256()
        times=[]
        for off in range(0,len(p.stdout),width+16):
            total,gpu=struct.unpack_from("<dd",p.stdout,off)
            check(math.isfinite(total) and 0<gpu<=total,"timer")
            times.append(gpu)
            scores.update(p.stdout[off+16:off+16+width])
        check(scores.hexdigest()==report["score_sha256"]["gpu"],"score drift")
        print(p.stderr.decode().strip(),"scores",scores.hexdigest())
        return times

    print("plain GPU median ms",median(measure()[8:]))
    rows=[[] for _ in NAMES]
    base=[]
    for trial in range(4):
        codes=[0]*8
        for block in range(12):
            k=1+(block+trial)%6
            codes.extend([0,k,k,0] if (block//6+trial)%2==0 else [k,0,0,k])
        codes.extend([0]*8)
        times=measure(codes)
        for off in range(8,56,4):
            a=codes[off:off+4]
            b=times[off:off+4]
            k=max(a)-1
            base.extend(t for t,c in zip(b,a) if not c)
            delta=sum(t if c else -t for t,c in zip(b,a))/6
            rows[k].append(delta)
            print(trial,off,NAMES[k],a,b,"ms per extra copy",round(delta,5))
    print("plain GPU median ms",median(measure()[8:]))
    print("probe zero-repeat median ms",median(base))
    for name,v in zip(NAMES,rows):
        print(name,"median extra ms",round(median(v),5),"positive",sum(x>0 for x in v),"/",len(v))
    print("PASS scores exact across six 64-position runs")


if __name__=="__main__":
    with TemporaryDirectory(dir="build/capture") as tmp:
        probe(Path(sys.argv[1]),Path(tmp))
