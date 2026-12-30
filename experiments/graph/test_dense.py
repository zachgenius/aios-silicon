"""End-to-end tests for the dense pass and the fixed-forward archive linker."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

from compiler import import_graph,pack
from emit import build
from ir import check,Graph
from test_graph import CASES,reference

CAP=Path("build/capture")
def fingerprint(blob):
    return hashlib.sha256(blob).hexdigest()


def run(root,payload,device="gpu",error=None):
    p=subprocess.run([root.resolve()/"run",device],input=payload,capture_output=True,cwd="/",timeout=120)
    if error:
        check(p.returncode==1 and error in p.stderr and not p.stdout,"rejection "+str(error))
        return
    check(p.returncode==0,p.stderr.decode()[-1200:])
    if device=="gpu":
        check(b"Apple M3 Max" in p.stderr,"GPU")
    return p.stdout


def validate(root):
    exe=root/"run"
    raw=exe.read_bytes()
    libs=subprocess.check_output(["otool","-L",exe]).lower()
    check(not any(x in libs for x in (b"libtorch",b"libpython",b"onnxruntime",b"coreml",b"mlx.",b"accelerate.framework")),"runtime dependency")
    check(b"newLibraryWithSource:" not in raw and b"kernel void " not in raw,"runtime Metal source")
    meta=json.loads((root/"manifest.json").read_text())
    check(len(meta["archives"])==meta["kernels"],"pipeline count")
    for i,h in enumerate(meta["archives"]):
        check(fingerprint((root/f"op{i}.archive").read_bytes())==h,"archive digest")
    print("executable",fingerprint(raw),"archives",len(meta["archives"]),
          fingerprint("".join(meta["archives"]).encode()),"weights",meta["weights_sha256"])
    return meta


def contract():
    rng=np.random.default_rng(273)
    g=Graph()
    def array(*shape):
        return rng.normal(size=shape).astype("float32")
    samples={}
    refs=[]
    # Both weight orientations, a deliberately asymmetric square, multi-batch,
    # odd tails along all three axes, no-bias and scalar fallback.
    for j,(rows,m,k,linear,bias) in enumerate([
            (32,32,32,True,False),(33,37,41,True,True),(65,64,37,False,False),
            (47,63,16,False,True),(64,96,72,True,True),(31,37,12,True,True),
            (32,32,32,False,False),(32,64,7,True,False),(32,32,8,True,True)]):
        x=array(2 if j==1 else 1,rows,k)
        name=f"x{j}"
        samples[name]=x
        a=g.input(name,x.shape,"float32")
        b=array(*((m,k) if linear else (k,m)))
        c=array(m) if bias else None
        y=g.matmul(a,g.constant(b),g.constant(c) if bias else None,linear=linear)
        g.outputs[name]=y
        refs.append(x.astype("float64")@(b.T if linear else b)+(c if bias else 0))
    # A mutable second operand must remain dynamic and present in the program.
    samples["dynamic"]=array(32,32)
    b=g.input("dynamic",(32,32),"float32")
    g.outputs["mutable"]=g.matmul(g.inputs["x0"],b)
    refs.append(samples["x0"].astype("float64")@samples["dynamic"])
    data=pack(g,samples)
    gold=np.concatenate([x.ravel() for x in refs])
    with tempfile.TemporaryDirectory(dir=CAP) as tmp:
        root=Path(tmp)/"archived"
        build(g,root,opt="dense",archive=True,dense_tile=32)
        meta=validate(root)
        print("selected",meta["dense"])
        check([r["call"] for r in meta["dense"]]==[0,1,2,3,4,6,8],"eligibility")
        plain=Path(tmp)/"source"
        build(g,plain,opt="dense",dense_tile=32)
        for device in ("cpu","gpu"):
            out=run(root,data,device)
            y=np.frombuffer(out,"<f4")
            np.testing.assert_allclose(y,gold,rtol=2e-5,atol=1e-5,equal_nan=False)
            print(device,y.size,"max abs",np.max(np.abs(y-gold)))
            check(run(plain,data,device)==out,"archive and source mismatch")
        run(root,data[:-1],error=b"incomplete request")
        (root/"op0.archive").rename(root/"absent")
        run(root,data,error=b"missing archive")
        (root/"absent").rename(root/"op0.archive")
        image=root/"data.bin"
        raw=image.read_bytes()
        image.write_bytes(bytes([raw[0]^1])+raw[1:])
        run(root,data,error=b"weight digest mismatch")
    print("PASS matrix orientation, bias, tail bounds, scalar fallback, strict archives and corrupt image")



def cases(name,seed):
    rng=np.random.default_rng(seed)
    if name=="image":
        return [dict(pixel_values=rng.standard_normal((1,3,224,224),dtype=np.float32)) for _ in range(3)]
    if name=="encoder":
        return [dict(input_ids=rng.integers(1,1124,(1,65),dtype=np.int64)) for _ in range(3)]
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    rows=[]
    for place in ("Italy","Japan","France"):
        ids=tok.encode("The capital of "+place+" is").ids
        prefix=tok.encode("Please answer the question briefly. "*8).ids
        rows.append(dict(input_ids=np.array([prefix[-(33-len(ids)):]+ids],dtype=np.int64)))
    return rows


def verify_source(source):
    for row in Path(__file__).with_name("SHA256SUMS").read_text().splitlines():
        sha,file=row.split()
        if Path(file).parent==source:
            with open(file,"rb") as f:
                check(hashlib.file_digest(f,"sha256").hexdigest()==sha,"fixture "+file)
            print(sha,file)


def compare(graph,refs,data,device,decisions):
    width=sum(v.size for v in graph.outputs.values())
    check(len(data)==width*(len(refs)+1) and data[:width]==data[-width:],"output size or isolation")
    worst=peak=0.0
    count=offset=0
    ids=[]
    for expected in refs:
        for ref,v in zip(expected,graph.outputs.values(),strict=True):
            check(v.shape==ref.shape and str(ref.dtype)==v.dtype,"output schema")
            y=np.frombuffer(data,v.dtype,v.count,offset).reshape(v.shape)
            delta=y.astype(np.float64)-ref
            check(np.isfinite(delta).all(),"nonfinite result")
            worst=max(worst,float(np.linalg.norm(delta.ravel())/max(1e-8,np.linalg.norm(ref.ravel()))))
            peak=max(peak,float(np.abs(delta).max()))
            count+=v.count
            offset+=v.size
            if decisions:
                check(np.array_equal(y.argmax(-1),ref.argmax(-1)),"class or token changed")
                ids.append(int(y.reshape(-1,y.shape[-1])[-1].argmax()))
    print(device,"values",count,"worst relative L2",worst,"max abs",peak,"final ids",ids,"hash",fingerprint(data))
    check(worst<1e-4,"forward mismatch")


def forward(name,variant=None):
    from collections import Counter
    source,task=CASES[name]
    verify_source(source)
    samples=cases(name,274)
    graph,model=import_graph(source,samples[0],task)
    refs=reference(model,source,samples)
    check(any(not np.array_equal(a,b) for a,b in zip(*refs[:2])),"constant fixture")
    folder=Path(tempfile.mkdtemp(dir=CAP,prefix="matrix-"+name+"-"))
    print("graph",name,"image",folder,"outputs",[v.shape for v in graph.outputs.values()])
    records=[pack(graph,x) for x in samples]
    payload=b"".join(records+[records[0]])
    print("requests A B C A",fingerprint(payload))
    control=None
    if variant:
        prior=Path((CAP/("matrix-"+name)).read_text().strip())/"indexed"
        control=validate(prior)
        cpu=fingerprint(run(prior,payload,"cpu"))
    else:
        prior=folder/"indexed"
    for opt in (("dense",) if variant else ("indexed","dense")):
        root=folder/opt
        print("build",name,opt)
        build(graph,root,source,opt=opt,archive=True,dense_tile=variant if isinstance(variant,int) else 32)
        meta=validate(root)
        if opt=="indexed":
            control=meta
        else:
            for k in ("inputs","outputs","weights_sha256","dispatches","operators","memory"):
                check(control[k]==meta[k],"changed graph "+k)
            check((root/"memory.json").read_bytes()==(prior/"memory.json").read_bytes(),"changed layout")
            rows=meta["dense"]
            check(rows,"missing dense projections")
            print("matrix counts",dict(Counter((x["rows"],x["cols"],x["k"],x["bias"],x["storage"]) for x in rows)))
            if name=="decoder":check(all(r["storage"]=="bf16" for r in rows),"weight precision")
        for device in (("gpu",) if name=="decoder" else ("gpu","cpu")):
            out=run(root,payload,device)
            compare(graph,refs,out,device,name!="encoder")
            if device=="cpu":
                if opt=="indexed":cpu=fingerprint(out)
                else:check(fingerprint(out)==cpu,"CPU drift")
        run(root,records[0][:-1],error=b"incomplete request")
        if name=="encoder":
            run(root,bytes([255])*8+records[0][8:],error=b"index outside tensor")
    if variant:return folder/"dense"
    (CAP/("matrix-"+name)).write_text(str(folder.resolve())+"\n")
    print("PASS",name,"full forward vs source, identical arena, A/B/C/A, bounds and strict deployment")


def forward_all():
    for name in ("encoder","image"):forward(name)


if __name__=="__main__":
    {"matrix_contract":contract,"matrix_forward":forward_all,
     "matrix_bf16":lambda:forward("decoder")}[sys.argv[1]]()
