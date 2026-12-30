"""Original block conformance harness. The runtime accepts tensors, no model names."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors.torch import save_file

from capture import capture
from emit import build
from ir import check
from route_source import load

ROOT = Path("build/capture")
SHAPES = ((1,1,8192),(1,8192,3),(1,32,128,128),(1,8))


def stimuli():
    j = np.arange(8192)
    return [[np.reshape(x,(1,1,8192)).astype("<f4") for x in xs] for xs in (
        [np.cos(.011*(j+7*p))*.07+np.sin(.037*(j%2048+p*11))*.12 for p in range(3)],
        np.random.default_rng(327).normal(0,.09,(3,8192)))]


def reference(tmp,streams):
    exe = tmp/"reference"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off",
                    Path(__file__).with_name("route_reference.cpp"),"-o",exe],check=True,timeout=60)
    rows = {}
    for r,xs in enumerate(streams):
        raw = subprocess.run([exe],input=b"".join(x.tobytes() for x in xs),
                             stdout=subprocess.PIPE,check=True,timeout=180).stdout
        at = 0
        for pos in range(len(xs)):
            def take(dtype,shape):
                nonlocal at
                v = np.frombuffer(raw,dtype,int(np.prod(shape)),at).reshape(shape)
                at += v.nbytes
                return v
            # C++ reference stores time-major convolution rows, and V by K.
            rows[r,pos] = (take("<f8",SHAPES[0]),take("<f8",(1,3,8192)).transpose(0,2,1),
                          take("<f8",SHAPES[2]).swapaxes(-1,-2),take("<u4",SHAPES[3]))
        check(at==len(raw),"FP64 coverage")
    return rows


def compare(a,b):
    check(len(a)==len(b)==4 and all(x.shape==y.shape==s for x,y,s in zip(a,b,SHAPES)),"IO")
    check(np.array_equal(a[3],b[3]),f"routing drift {a[3]} vs {b[3]}")
    values = []
    for x,y in zip(a[:3],b[:3]):
        target = y.astype(np.float64)
        norm = np.sqrt(np.sum(target**2))
        err = np.sqrt(np.sum((x-target)**2))/norm if norm else np.inf
        check(np.isfinite(err) and err<1e-4,f"relative error {err}")
        values.append(err)
    return values


def oracle(model,inputs,streams,ref):
    rows = {}
    ids = []
    handle = model.layer.mlp.gate.register_forward_hook(lambda m,x,y:ids.append(y[-1].numpy()))
    try:
        for r,xs in enumerate(streams):
            h,s = inputs["history"],inputs["memory"]
            for pos,x in enumerate(xs):
                y,h,s = model(torch.from_numpy(x),h,s)
                check(len(ids)==1,"one router per step")
                row = y.numpy().copy(),h.numpy().copy(),s.numpy().copy(),ids.pop().copy()
                rows[r,pos] = row
                print("upstream",r,pos,"IDs",*row[3][0],"vs FP64",*compare(row,ref[r,pos]))
    finally:
        handle.remove()
    check(len({tuple(row[3][0]) for row in rows.values()})>=3,"insufficient routing diversity")
    return rows


def exercise(root,graph,mode,streams,ref,source):
    binary = (root/"run").resolve()
    rows = {}
    digest = hashlib.sha256()
    order = [(r,p) for p in range(3) for r in range(2)]+[(1,0),(0,0)]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen([binary,mode],cwd="/",stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            for r,pos in order:
                # Feed back this backend's own states only. The fixture supplies
                # the next layer input externally, independent of router choices.
                states = rows[r,pos-1][1:3] if pos else [np.zeros(s,"<f4") for s in SHAPES[1:3]]
                proc.stdin.write(b"".join(x.tobytes() for x in (streams[r][pos],*states)))
                proc.stdin.flush()
                out = []
                for v in graph.outputs.values():
                    raw = proc.stdout.read(v.size)
                    if len(raw)!=v.size:
                        log.seek(0)
                        raise RuntimeError("short output "+log.read().decode()[-1200:])
                    digest.update(raw)
                    out.append(np.frombuffer(raw,v.dtype).reshape(v.shape))
                if (r,pos) in rows:
                    check(all(x.tobytes()==y.tobytes() for x,y in zip(rows[r,pos],out)),"reset")
                rows[r,pos] = out
                print(mode,r,pos,"IDs",*out[3][0],"vs FP64",*compare(out,ref[r,pos]),
                      "vs upstream",*compare(out,source[r,pos]))
            proc.stdin.close()
            check(not proc.stdout.read(1) and proc.wait(timeout=30)==0,"native exit")
            log.seek(0)
            text = log.read().decode()
            jobs = len(order)
            commands = jobs if mode=="gpu" else 0
            check(f"jobs={jobs} submissions={commands} waits={commands}" in text and
                  (mode!="gpu" or "GPU Apple M3 Max" in text),"backend")
            print(text.strip(),mode,"outputs",digest.hexdigest())
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdin.close()
            proc.stdout.close()
    return rows


def deploy(g,root,source,*,archive=False):
    build(g,root,source,opt="plain",archive=archive)
    binary = root/"run"
    deps = subprocess.check_output(["otool","-L",binary],text=True).lower()
    check(not any(k in deps for k in ("libtorch","libpython","mlx.","coreml","accelerate.framework",
                                      "onnxruntime")),"runtime dependencies")
    if archive:
        meta = json.loads((root/'manifest.json').read_text())
        check(len(meta["archives"])==meta["kernels"] and b"newLibraryWithSource:" not in binary.read_bytes(),
              "runtime compilation")
        print("strict archives",len(meta["archives"]))
    print("binary",hashlib.sha256(binary.read_bytes()).hexdigest(),"libraries",
          [Path(s.split(" (")[0]).name for s in deps.splitlines()[1:]])


@torch.no_grad()
def main():
    model,inputs,weights = load()
    graph = capture(model,inputs)
    routes, = [out for op,_,out,_ in graph.calls if op=="topk_indices"]
    graph.outputs["routes"] = routes
    check([v.shape for v in graph.outputs.values()]==list(SHAPES),"block outputs")
    print("selected weight bytes",sum(y.size for op,_,y,_ in graph.calls if op=="index_rows"))
    streams = stimuli()
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        tmp = Path(d)
        ref = reference(tmp,streams)
        source = oracle(model,inputs,streams,ref)
        # Header-verified original slices, rewrapped without changing BF16 bits.
        save_file(weights,tmp/"block.safetensors")
        root = Path(tempfile.mkdtemp(dir=ROOT,prefix="route-"))/"image"
        deploy(graph,root,tmp)
        for mode in ("cpu","gpu"):
            exercise(root,graph,mode,streams,ref,source)
    (ROOT/"route-current").write_text(str(root.resolve())+"\n")
    print("image",root)
    print("PASS block zero, six distinct positions, ordered routes, own-state feedback and both resets")


if __name__=="__main__":
    main()
