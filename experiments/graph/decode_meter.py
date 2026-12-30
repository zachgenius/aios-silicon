"""Measure one real autoregressive trajectory and the isolated recorded matrix calls."""
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import json
import struct
import subprocess
import sys

from stream_bench import load_monitor,trial
from stream_build import build,calls,HERE,ISA
from stream_fresh import fresh
from reason import verify,digest,worker
from ir import check

SCAN = """#include <metal_stdlib>
using namespace metal;
kernel void probe(device const uint4* w [[buffer(1)]],device uint* y [[buffer(4)]],
                  uint i [[thread_position_in_grid]]){
    uint4 v=w[i];
    uint total=simd_sum((v.x+v.y)+(v.z+v.w));
    if(!(i%32))y[i/32]=total;
}"""


def meter(image,compiler,frozen,tmp,selected=None):
    build(image,compiler,tmp,16,4,frozen,True,1,parallel=True)
    from causal_pack import compile_one,save
    # Link the tested binary archives, including the existing full vocabulary head.
    meta=json.loads((image/"manifest.json").read_text())
    pre=calls(compiler,"short")
    mapping={pre[p["call"]][5]:p["k"] for p in meta["binding"]["short"]["dense"]}
    depth=[mapping.get(op[5],0) for op in calls(compiler,"graph")]
    depth[-1]=1024
    (tmp/"measure.inc").write_text("constexpr unsigned depths[]={"+",".join(map(str,depth))+"};\n")
    for path in frozen.iterdir():
        if path.suffix in (".archive",".metallib"):
            # Replace temporary links and regenerated archives, never the frozen files.
            path_tmp=tmp/(path.name+".link")
            path_tmp.symlink_to(path)
            path_tmp.replace(tmp/path.name)
    if selected:
        for name in ("pickTiles","reducePick"):
            for suffix in (".archive",".metallib"):
                link=tmp/(name+suffix+".selected")
                link.symlink_to(selected/(name+suffix))
                link.replace(tmp/(name+suffix))
            print("testing exported selector",name,digest(tmp/(name+".archive")))
    save(tmp,"scan",compile_one(SCAN))
    exe=tmp/"meter"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-ffp-contract=off",
                    "-Wl,-dead_strip","-framework","Foundation","-framework","Metal",
                    "-DAIOS_STREAM","-DAIOS_STREAM_ACT","-DAIOS_DECODE_METER","-DAIOS_STREAM_PICK",
                    "-iquote",compiler,"-iquote",tmp,HERE/"decode_meter.mm","-o",exe],check=True)
    print("meter",digest(exe),"scan",digest(tmp/"scan.archive"))
    return exe


def run(exe,ids,expected,mode):
    p=subprocess.run([exe,mode],input=struct.pack(f"<I{len(ids)}I",len(ids),*ids),
                     capture_output=True,timeout=150)
    print(p.stderr.decode()[-800:])
    check(p.returncode==0,"meter exit")
    header,*lines=p.stdout.decode().splitlines()
    check(list(map(int,header.split()[7:]))==expected,"frozen history")
    print("trajectory",len(ids),expected)
    samples={}
    for line in lines:
        print(line)
        tag,n,rep,key,x=line.split()
        check(tag=="meter" and int(n)==len(ids) and float(x)>0,"record")
        if int(rep)>=0:
            samples.setdefault(key,[]).append(float(x))
    keys=("full","inner","head","scan_inner","scan_head") if mode=="meter" else (
        "full","skip_inner","skip_head","skip_matrices","skip_attention","skip_all","pick")
    if mode=="tune":
        keys=("full","g32","g64","fast","fast32","fast64","pick","pick_fast")
    if mode=="balance":
        keys=("full","g32","fast","fast32")
    check(set(samples)==set(keys),"missing mode")
    for name in keys:
        check(len(samples[name])==(16 if mode=="balance" else 8),"rounds")
        if mode in ("ablate","tune","balance"):
            reference="pick" if name.startswith("pick") else "full"
            delta=[a-b for a,b in zip(samples[reference],samples[name])]
            print("summary",len(ids),name,"ms",round(median(samples[name]),5),
                  "saved_ms",round(median(delta),5) if name!=reference else "-","wins",sum(x>0 for x in delta))
            continue
        mb=0 if name=="full" else 311.164928 if name.endswith("head") else 880.80384
        ms=median(samples[name])
        print("summary",len(ids),name,"ms",round(ms,5),"logical_GB_s",round(mb/ms,2) if mb else "-")
    print("PASS",mode,"replay and frozen trajectory checks")


def verify_stream(root):
    index=root/"stream.json"
    check(digest(index)=="f52296234f7e5ead9bf8cd15a2c6f95d93c164f461f47bea73b4abae736a56fe","E520")
    for name,sha in json.loads(index.read_text())["files"].items():
        check(digest(root/name)==sha,name)


if __name__=="__main__":
    mode=sys.argv[4] if len(sys.argv)>4 else "meter"
    check(mode in ("meter","ablate","tune","balance"),"experiment")
    image,compiler,frozen=(Path(x).resolve() for x in sys.argv[1:4])
    t=verify(image)
    verify_stream(frozen)
    with TemporaryDirectory(dir="build/capture") as tmp:
        exe=meter(image,compiler,frozen,Path(tmp).resolve()/"worker")
        with load_monitor():
            for _,ids,_ in fresh(t):
                if len(ids) in (128,4096):
                    with worker([frozen/"window","single"]) as p:
                        expected,_=trial(p,"single",ids,17)
                    run(exe,ids,expected,mode)
