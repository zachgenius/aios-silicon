"""Compare independent source forwards with one compiled graph across requests."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

from compiler import export,pack
from ir import check

ROOT=Path("models/graphs")
CASES={
    "encoder":(ROOT/"text","auto"),
    "decoder":(Path("models/qwen3"),"auto"),
    "quantized":(ROOT/"gguf/tinyllamas/stories15M-q8_0.gguf","causal-lm"),
    "image":(ROOT/"image","auto"),
    "vision":(ROOT/"vision/mnist-12.onnx","auto"),
    "exchange":(ROOT/"text/onnx/model.onnx","auto"),
}


def examples(name):
    if name=="image":
        x=np.random.default_rng(89).normal(size=(1,3,224,224)).astype("float32")
        return [{"pixel_values":x},{"pixel_values":-x}]
    if name=="vision":
        x=np.random.default_rng(89).normal(size=(1,1,28,28)).astype("float32")
        return [{"Input3":x},{"Input3":-x}]
    if name=="decoder":
        from tokenizers import Tokenizer
        t=Tokenizer.from_file("models/qwen3/tokenizer.json")
        rows=[t.encode("The capital of "+place+" is").ids for place in ("France","Japan")]
    else:
        rows=[[1,2,3,4,5],[5,7,11,13,17]]
    cases=[dict(input_ids=np.array([row],dtype="int64")) for row in rows]
    if name=="exchange":
        for case in cases:
            case.update(token_type_ids=np.zeros_like(case["input_ids"]),
                        attention_mask=np.ones_like(case["input_ids"]))
        cases[1]["attention_mask"][0,-1]=0
    return cases


def reference(model,source,samples):
    if model is None:
        import onnxruntime as ort
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=2
        session=ort.InferenceSession(str(source),opts,providers=["CPUExecutionProvider"])
        return [session.run(None,s) for s in samples]
    import torch
    with torch.no_grad():
        results=[]
        for s in samples:
            output=model(**{k:torch.from_numpy(a) for k,a in s.items()})
            results.append([t.numpy() for t in output.to_tuple()])
        return results


def verify(name,paired=False,opt="plain"):
    source,task=CASES[name]
    print("case",name,source,"task",task,flush=True)
    for row in Path(__file__).with_name("SHA256SUMS").read_text().splitlines():
        sha,file=row.split()
        if Path(file)==source or Path(file).parent==source:
            with open(file,"rb") as f:
                check(hashlib.file_digest(f,"sha256").hexdigest()==sha,"fixture "+file)
            print(sha,file,flush=True)
    samples=examples(name)
    root=Path(tempfile.mkdtemp(prefix=name+"-",dir="build/capture"))/"image"
    print("deployment",root,flush=True)
    graph,model=export(source,samples[0],task,root,opt=opt)
    if opt=="indexed":
        meta=json.loads((root/"manifest.json").read_text())
        print("indexed operators",meta["operators"])
        if name in ("encoder","exchange"):
            check("indexed_matmul" in meta["operators"],"missing indexed matrix coverage")
    if paired:
        rows=Path("results/2026-12-23-memory-baseline.txt").read_text().splitlines()
        control=next(row.split() for row in rows if row.startswith(f"baseline {name} "))
        mem=json.loads((root/"manifest.json").read_bytes())["memory"]
        check([mem["original_constant_bytes"],mem["original_mutable_bytes"]]==
              list(map(int,control[2:4])),"E89 size drift")
        check(mem["mutable_bytes"]<mem["original_mutable_bytes"],"no activation savings")
        if name in ("decoder","quantized"):
            check(mem["constant_bytes"]<mem["original_constant_bytes"],"no stored weight savings")
    refs=reference(model,source,samples)
    check(len(graph.outputs)==len(refs[0]),"output count")
    check(any(not np.array_equal(x,y) for x,y in zip(*refs)),"constant fixture")
    binary=(root/"run").resolve()
    libs=subprocess.check_output(["otool","-L",binary],text=True)
    check(not any(s in libs.lower() for s in ("libtorch","libpython","onnxruntime","coreml","mlx.","accelerate.framework")),"runtime library leak")
    print("native libraries",[Path(s.split(" (")[0]).name for s in libs.splitlines()[1:]],flush=True)
    first,second=[pack(graph,s) for s in samples]
    width=sum(v.size for v in graph.outputs.values())
    for device in ("cpu","gpu"):
        p=subprocess.run([binary,device],input=first+second+first,capture_output=True,cwd="/",timeout=300)
        print(p.stderr.decode()[:1200].strip(),flush=True)
        check(p.returncode==0 and len(p.stdout)==3*width,"execution or output size")
        if device=="gpu":
            check(b"jobs=3 submissions=3 waits=3" in p.stderr,"submission count")
        check(p.stdout[:width]==p.stdout[-width:],"A/B/A contamination")
        if paired:
            digest=hashlib.sha256(p.stdout).hexdigest()
            print("observed",name,device,digest,flush=True)
            check(f"expected {name} {device} {digest}" in rows,"output bits differ from E89")
        err=rel=0
        count=0
        best=[]
        pos=0
        for case in refs:
            for ref,v in zip(case,graph.outputs.values(),strict=True):
                check(v.shape==ref.shape and str(ref.dtype)==v.dtype,"output ABI")
                y=np.frombuffer(p.stdout,dtype=v.dtype,count=v.count,offset=pos).reshape(v.shape)
                pos+=v.size
                delta=y.astype("float64")-ref
                count+=v.count
                check(np.isfinite(delta).all(),"non-finite")
                err=max(err,np.abs(delta).max())
                rel=max(rel,np.linalg.norm(delta.ravel())/max(1e-8,np.linalg.norm(ref.ravel())))
                if name in ("decoder","quantized","vision","image"):
                    check(np.array_equal(y.argmax(-1),ref.argmax(-1)),"decision drift")
                    best.append(int(y.reshape(-1,y.shape[-1])[-1].argmax()))
        print(device,"values",count,"relative_l2",float(rel),"max_abs",float(err),"last_ids",best,flush=True)
        check(rel<1e-4,"numeric error")
        if name=="decoder":
            check(best[0]==12095,"France token drift")
    bad=subprocess.run([binary,"cpu"],input=first[:-1],capture_output=True)
    check(bad.returncode==1 and not bad.stdout and b"incomplete request" in bad.stderr,"truncated input")
    if name=="encoder":
        invalid=bytearray(first)
        invalid[:8]=(1<<40).to_bytes(8,"little")
        for device in ("cpu","gpu"):
            p=subprocess.run([binary,device],input=invalid,capture_output=True)
            check(p.returncode==1 and not p.stdout and b"index outside tensor" in p.stderr,"bad gather index")
        print("PASS invalid indices on both devices")
    print("PASS",name,"native CPU and Metal vs source, A/B/A, truncated input",flush=True)


if __name__=="__main__":
    verify(sys.argv[1],"--paired" in sys.argv[2:],"indexed" if "--indexed" in sys.argv[2:] else "plain")
