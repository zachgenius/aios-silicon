"""E230–231. Link archived causal grids and smaller matrix tiles into the native window image."""
import sys,re,json
sys.path.insert(0,"experiments/ane")
from curve_dense import (sources,BASE,ENV,Path,np,require,tempfile,subprocess,digest,record,
                         prompt,snapshot,linked,kernels,FMA)
from straight import body,compile_host,compile_one,save
from probes import folder

def link(root,base=BASE,*,exclude=()):
    for p in base.iterdir():
        if p.suffix in (".archive",".metallib",".inc") or p.name in ("data.bin","manifest.json"):
            if p.name!="straight.inc" and p.stem not in exclude:(root/p.name).hardlink_to(p)

def compile_groups(root):
    code,_=sources(root)
    (root/"four.metal").unlink()
    header,*functions="\n".join(code[:-5]).split("kernel void ")
    common="\n".join(code[-5:-3])
    entries={}
    def archive(name,source):
        require(name not in entries,"duplicate kernel")
        raw=compile_one(source)
        save(root,name,raw)
        entries[name]=digest(raw)
    for src in functions:
        name,args=src.split("(",1)
        archive("group_"+name,header+"kernel void probe("+args)
    for src in code[-3:]:
        name,args=src.split("kernel void ")[1].split("(",1)
        archive("group_"+name,header+common+"\nkernel void probe("+args)
    require(len(entries)==57,"causal pipeline count")
    print("archived groups",len(entries),flush=True)
    # Only replace extents in validated index expressions. The original arena
    # allocation is retained, each smaller temporary fits in its original slot.
    require(digest((BASE/"prefill.inc").read_bytes())==
            "c42c577f5fbb9b544e66819a0dde7fc6f2ebb604ff853fea5e756fffec805e15","tile ABI")
    for i,shader in kernels(BASE/"prefill.inc"):
        if i not in (2,3,4,11,13,14,19):continue
        prefix,expr=shader.split("thread_position_in_grid]]){")
        for rows in (32,64,128):
            reduced=re.sub(r"\b(256|16384|32768)\b",lambda m:str(int(m[1])//256*rows),expr)
            require(reduced!=expr,"extent")
            archive(f"mini{rows}_{i}",prefix+"thread_position_in_grid]]){"+reduced)
    require(len(entries)==78,"small pipeline count")
    raw=json.dumps(entries,sort_keys=True)
    (root/"groups.json").write_text(raw)
    print("group and tile archive manifest",digest(raw.encode()))

def program(root,*,direct_w=False,slots=None):
    tile=body(root,True,True,False,direct_w=direct_w,slots=slots)
    def smaller(m):
        kernel,threads=map(int,m.groups())
        if kernel==26:return m[0]  # Final vocabulary projection uses one selected row.
        require(threads%256==0,"tile grid")
        return f"local[{kernel}],z.rows*{threads//256},"
    mini=re.sub(r"w\.pre\[(\d+)\],(\d+),",smaller,tile)
    mini=mini.replace("void tile(bool select)","void mini(Pipe __strong *local,bool select)")
    require(mini.count("w.pre[")==1,"unspecialized tile")
    return body(root,False,True,False)+tile+mini

def build():
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="grouped-")).resolve()
    link(root)
    compile_groups(root)
    (root/"straight.inc").write_text(program(root))
    compile_host(root,["-DAIOS_JOIN_KV","-DAIOS_GROUPED"])
    return root

def invoke(root,ids,k=4,mode="auto",score=True):
    p=subprocess.run([root/"window","scores" if score else "generate"],input=b"".join(record(x,k) for x in ids),
                     capture_output=True,env=dict(ENV,AIOS_TAIL=mode),timeout=240)
    require(p.returncode==0,p.stderr.decode()[-800:])
    if score:
        out=np.frombuffer(p.stdout,"<f4").reshape(len(ids),k,151936)
        require(np.isfinite(out).all(),"finite scores")
        return out
    return p.stdout

def verify(root):
    rng=np.random.default_rng(230)
    sizes=[513,1,2,3,4,5,7,8,15,16,21,30,31,32,33,63,64,65,127,128,129,255,256,257,271,287,288,289,511,512]
    ids=[rng.integers(2,120000,n).tolist() for n in sizes]
    ids+=[ids[0],ids[12]]
    ref=invoke(BASE,ids)
    for mode in ("auto","legacy"):
        out=invoke(root,ids,mode=mode)
        mismatch=[len(x) for x,a,b in zip(ids,ref,out) if a.tobytes()!=b.tobytes()]
        print(mode,"sizes",sizes,"bitwise mismatches",mismatch,"hash",digest(out.tobytes()))
        require(not mismatch,"score mismatch")
    short=[ids[i] for i in (1,2,3,4,5,6,7,9,10,12,23,25)]
    gold=invoke(BASE,short)
    for mode in ("2","4","8"):
        require(invoke(root,short,mode=mode).tobytes()==gold.tobytes(),"group "+mode)
    fresh=invoke(root,[prompt(257)],1,"tile")
    require(np.isfinite(fresh).all(),"padded capacity")
    require(invoke(root,ids,mode="submit").tobytes()==ref.tobytes(),"single submission")
    print("PASS fresh 257-token padded extent and submitted tails")
    for n,k,mode,why in [(0,1,"auto","bounds"),(32769,1,"auto","bounds"),(1,65,"auto","bounds"),
                        (1,1,"bad","tail mode")]:
        p=subprocess.run([root/"window","generate"],input=np.array([n,k,42],"<u4").tobytes(),
                         env=dict(ENV,AIOS_TAIL=mode),capture_output=True,timeout=30)
        require(p.returncode==1 and why.encode() in p.stderr and not p.stdout,"guard "+why)
    print("PASS strict archived execution, exact histories, request reset, boundaries and guards")

if __name__=="__main__":
    snapshot()
    root=build()
    verify(root)
    Path("build/isa/grouped").write_text(str(root)+"\n")
    snapshot()
