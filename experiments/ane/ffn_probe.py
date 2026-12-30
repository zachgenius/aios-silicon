"""E200. Measure the first dense FFN and derive a necessary split break-even condition."""
from pathlib import Path
from statistics import median
import os,struct,subprocess,sys,tempfile
import numpy as np
from transfer import snapshot,require
sys.path[:0]=["experiments/isa","experiments/graph"]
from straight import linked,folder,FLAGS,digest
from test_window import prompt

BASE=folder("joined")
ENV=dict(os.environ,AIOS_TILE="square",AIOS_SEGMENT="16",AIOS_PREFILL_GROUP="1",
         AIOS_KV_SLICE="512",AIOS_REDUCTION="native")
N,D,H=256,1024,3072


def build(root,shared=False,extra_flags=()):
    for p in BASE.iterdir():
        if p.name!="straight.inc" and (p.name=="data.bin" or p.suffix in (".archive",".metallib",".inc")):
            (root/p.name).hardlink_to(p)
    src=(BASE/"straight.inc").read_text()
    require(digest(src.encode())=="611025bc85edbdcaf56e8e78f8f2632ebb97fe20e3e602b6dcc5edab9d5945d3","schedule")
    tile=src.split("void tile(bool select){")[1]
    prefix=tile[:tile.index("    product<projectionLayout[29]")]
    # Bind saved post-attention rows for both projections. The normal arena
    # reuses that address for the activation after the two reads.
    extra="""
    void prefix(){"""+prefix+"""}
    void ffn(Buffer saved){
        for(unsigned i:{29u,30u}){
            z.m=3072;z.w=1024;params();bind(0,saved);bind(4,w.activation);
            dispatch(w.arrange,tileRows*1024/4);
            bind(0,w.activation);bind(1,w.packed,w.offsets[i]);bind(4,w.data,pp::calls[i].off[4]);
            dispatch(w.planned[projectionLayout[i]],(tileRows/16)*(3072/16)*32/4);
        }
"""
    lines=tile.splitlines()
    start=next(i for i,t in enumerate(lines) if "product<projectionLayout[30]>" in t)+1
    require("w.pre[23]" in lines[start] and "Layout[32]" in lines[start+1],"FFN")
    if shared:
        # Sensitivity run only. Substitute one value at the first residual add.
        add=lines[start+2]
        require("w.pre[21]" in add and "1192136704" in add,"residual")
        replacement="""    if(z.start==0 && w.staging){
        auto c=pp::calls[33];bind(0,w.data,c.off[0]);bind(1,w.staging);bind(4,w.data,c.off[4]);
        dispatch(w.pre[c.kernel],c.threads);
    }else """+add
        require(src.index(add)>src.index("void tile("),"tile")
        src=src.replace(add,replacement,1)
    (root/"straight.inc").write_text(src+extra+"\n".join(lines[start:start+2])+"\n}\n")
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc","-Wl,-dead_strip",
                    *FLAGS,*extra_flags,*(["-DAIOS_SHARED_FFN","-framework","QuartzCore"] if shared else []),"-DAIOS_JOIN_KV","-framework","Metal","-framework","Foundation","-framework","IOSurface",
                    "-iquote",root,Path(__file__).with_suffix(".mm"),"-o",root/"probe"],check=True)
    print("probe",digest((root/"probe").read_bytes()))


def program(root,weights,style):
    header=Path(__file__).with_name("query.mil").read_text().split("        tensor<fp16, [2048")[0]
    lines=[header.replace(", 1, 64]",", 1, 256]")]
    blob=bytearray(64)
    struct.pack_into("<II",blob,0,3,2)
    def emit(name,channels,expr):
        lines.append(f'        tensor<fp16, [1, {channels}, 1, 256]> {name} = {expr}[name = string("{name}")];')
    def conv(name,source,matrix):
        m,k=matrix.shape
        w=(matrix*1024).astype("<f2")
        require(np.array_equal(w.astype("f8")/1024,matrix),"weight conversion")
        offset=len(blob)
        block=bytearray(64)
        struct.pack_into("<IIQQ",block,0,0xdeadbeef,1,w.nbytes,offset+64)
        blob.extend(block+w.tobytes())
        typ=f"tensor<fp16, [{m}, {k}, 1, 1]>"
        lines.append(f'        {typ} w{name} = const()[name = string("w{name}"), val = {typ}(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64({offset})))];')
        emit(name,m,f"conv(x = {source}, weight = w{name}, strides = unit, dilations = unit, groups = group, pad_type = padding, pad = zero)")
    g,u,d=weights
    m=len(g)
    conv("gate","input",g)
    conv("up","input",u)
    def scale(name,x,v):
        lines.append(f'        fp16 s{name} = const()[name = string("s{name}"), val = fp16({v})];')
        emit(name,m,f"mul(x = {x}, y = s{name})")
    if style=="sigmoid":
        scale("raw","gate",1/128)
        emit("sig",m,"sigmoid(x = raw)")
        emit("act",m,"mul(x = sig, y = raw)")
    else:
        # SiLU(t) = (t/2) * (1 + tanh(t/2)).
        scale("halfway","gate",1/256)
        emit("th",m,"tanh(x = halfway)")
        lines.append('        fp16 one = const()[name = string("one"), val = fp16(1.0)];')
        emit("plus",m,"add(x = th, y = one)")
        emit("act",m,"mul(x = halfway, y = plus)")
    scale("scaled","up",1/1024)
    emit("prod",m,"mul(x = act, y = scaled)")
    conv("output","prod",d)
    (root/"weights.bin").write_bytes(blob)
    (root/"ffn.mil").write_text("\n".join(lines)+"\n    } -> (output);\n}\n")


def main(root):
    snapshot()
    build(root)
    actions,calls=linked(BASE,True)
    end=max(i for i,t in enumerate(actions) if t[0]==1)+1
    work=[(16 if i<end else 1)*N*m*k for i,(op,m,k) in enumerate(actions) if op==5]
    ffn=[(16 if i<end else 1)*N*m*k for i,(op,m,k) in enumerate(actions) if op==5 and H in (m,k)]
    require(len(ffn)==84 and len(work)==196 and sum(ffn)==433*3*N*H*D,"work")
    print("4K projection MACs",sum(work),"FFN",sum(ffn),"fraction",sum(ffn)/sum(work))
    tokens=np.asarray(prompt(4096)[:N],"<i8").tobytes()
    print("tokens",digest(tokens))
    def run(mode):
        p=subprocess.run([root/"probe",mode],cwd=root,env=ENV,stdout=subprocess.PIPE,input=tokens,timeout=90)
        print(p.stdout.decode(),end="")
        require(p.returncode==0,mode)
        a=np.array([list(map(float,s.split()[1:])) for s in p.stdout.decode().splitlines()
                    if s.startswith("gpu_ms" if mode=="metal" else "ane_ms")])
        require(len(a)==9 and np.isfinite(a).all() and a.min()>0,"times")
        return np.median(a,axis=0)
    def mat(i):
        _,m,k=actions[i]
        raw=np.fromfile(BASE/"data.bin","<u2",m*k,offset=calls[i][5])
        return (raw.astype("<u4")<<16).view("<f4").astype("f8").reshape(m,k)
    def read(name):
        y=np.fromfile(root/name,"<f4").reshape(N,D)
        require(np.isfinite(y).all(),name)
        return y
    g,u,d=map(mat,(29,30,32))
    gpu=run("metal")[0]
    x=read("x.bin")
    print("activation",digest(x.tobytes()))
    a=x@g.T
    hidden=(a/(1+np.exp(-a)))*(x@u.T)
    full=hidden@d.T
    norm=np.linalg.norm(full)
    err=np.linalg.norm(read("metal.bin")-full)/norm
    require(err<1e-4,"GPU numerical control")
    print("GPU full rel",err)
    widths=(512,1024,1536,3072)
    for m,style in ([(m,"sigmoid") for m in widths]+[(m,"tanh") for m in reversed(widths)]):
        print("width",m,style)
        program(root,(g[:m],u[:m],d[:,:m]),style)
        snapshot()
        ev,total=run("ane")
        target=hidden[:,:m]@d[:,:m].T
        delta=read("ane.bin")-target
        rel=np.linalg.norm(delta)/np.linalg.norm(target)
        print("local relative",rel,"ideal remainder relative",np.linalg.norm(delta)/norm,"max abs",abs(delta).max())
        require(np.isfinite(rel) and rel<0.05,"invalid probe output")
        print("screen",m,style,"evaluate",ev,"roundtrip",total,"GPU full before",gpu)
    after=run("metal")[0]
    require(digest(read("x.bin").tobytes())==digest(x.tobytes()),"activation repeat")
    print("GPU full after",after)
    snapshot()
    print("PASS finite repeated outputs and gross sanity only, no inference eligibility or placement claim")


if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
        main(Path(tmp).resolve())
