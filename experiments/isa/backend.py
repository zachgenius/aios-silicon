"""Lower fixed-shape FP32 graph products to the two tested G15S programs."""
from math import prod
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from native import emit
from probes import check
HERE=Path(__file__).resolve().parent
GRAPH=HERE.parent/"graph"
sys.path.insert(0,str(GRAPH))
from compiler import pack
from emit import build


def matrix(call):
    op,args,out,_=call
    if op not in ("linear","matmul"):
        return None
    a,b=args[:2]
    m,k=a.shape[-2:]
    n=out.shape[-1]
    linear=op=="linear"
    check(all(v.dtype=="float32" for v in (*args,out)),"matrix format")
    check(b.shape[-2:]==((n,k) if linear else (k,n)),"right shape")
    check(len(args)==2 or (len(args)==3 and args[2].shape==(n,)),"bias")
    batch=out.shape[:-2]
    ba,bb=(prod(v.shape[:-2]) for v in (a,b))
    check(ba in (1,prod(batch)) and bb in (1,prod(batch)),"partial batch broadcast")
    width=2
    while width<k:
        width*=4
    check(width<=2048 and width*out.count<=4194304,"packed extent")
    return m,k,n,ba,bb,width,int(linear)


def compile_graph(graph,*,direct=False):
    shapes=[matrix(call) for call in graph.calls]
    chosen=[s for s in shapes if s]
    check(chosen,"no products")
    print("graph",len(shapes),"matrix calls",len(chosen),"unique shapes",sorted(set(chosen)))
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="deploy-")).resolve()/"image"
    # The window switch leaves native host selection to the caller. Use plain
    # uncompressed C++ operation bodies to preserve FP32 tensor addressing.
    build(graph,root,window=True)
    readers={}
    if direct:
        from direct import program
        for s in dict.fromkeys(chosen):
            readers[s]=len(readers)+1
            program(root,f"direct{readers[s]}",s)
    rows=["{"+",".join(map(str,(*s,readers.get(s,0))))+"}" if s else "{}" for s in shapes]
    (root/"matrices.inc").write_text(f"constexpr unsigned readerCount={len(readers)};\n"
                                    +"constexpr Matrix shapes[]={"+",".join(rows)+"};\n")
    for source,target in [("aaa","mma"),("mmm","aaa")]:
        lib,_,path=emit(root,source,target)
        shutil.copyfile(lib,path.with_suffix(".metallib"))
    exe=root/"run"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc","-Wl,-dead_strip",
                    "-framework","Metal","-framework","Foundation","-iquote",str(root),
                    str(HERE/"host.mm"),"-o",exe],check=True)
    libs=subprocess.check_output(["otool","-L",exe],text=True).splitlines()[1:]
    print("linked",[Path(line.split(" (")[0]).name for line in libs])
    check(not any(key in line.lower() for line in libs for key in
                  ("libtorch","libpython","onnxruntime","coreml","mlx.","accelerate.framework")),"ML library")
    binary=exe.read_bytes()
    check(not any(token in binary for token in
                  (b"kernel void ",b"newLibraryWithSource:")), "embedded MSL or runtime compilation")
    print("PASS no embedded MSL or source compilation selector")
    print("deployment",root.relative_to(Path.cwd()))
    return exe,len(chosen)


def verify_source(path):
    expected=dict(reversed(line.split()) for line in (GRAPH/"SHA256SUMS").read_text().splitlines())
    with path.open("rb") as f:
        sha=hashlib.file_digest(f,"sha256").hexdigest()
    check(sha==expected[str(path)],"checkpoint digest")
    print(path,sha)


def execute(graph,samples):
    exe,count=compile_graph(graph)
    a,b=[pack(graph,s) for s in samples]
    p=subprocess.run([exe],input=a+b+a,capture_output=True,cwd="/",timeout=120)
    msg=p.stderr.decode().strip()
    print(msg)
    size=sum(v.size for v in graph.outputs.values())
    check(not p.returncode and len(p.stdout)==3*size and
          f"jobs=3 matrices={3*count} " in msg and f"submissions={3*count} waits={3*count}" in msg,"execution")
    check(p.stdout[:size]==p.stdout[-size:] and p.stdout[:size]!=p.stdout[size:2*size],"request isolation")
    bad=subprocess.run([exe],input=a[:-1],capture_output=True,timeout=30)
    check(bad.returncode==1 and not bad.stdout and b"incomplete request" in bad.stderr,"partial input")
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        d=Path(tmp)
        for name in ("run","data.bin","mma.metallib","aaa.metallib","aaa.archive"):
            (d/name).hardlink_to(exe.parent/name)
        missing=subprocess.run([(d/"run").resolve()],input=a,capture_output=True,timeout=30)
        check(missing.returncode==1 and not missing.stdout and
              b"archive" in missing.stderr,"missing program")
        print("PASS missing arithmetic archive rejected before output")
    return exe,np.frombuffer(p.stdout[:2*size],dtype="<f4").reshape(2,-1)
