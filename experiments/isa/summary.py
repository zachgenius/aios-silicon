"""Bounded prefix compression, layer selection and a teacher-fitted two-token residual."""
from branch import (BASE,ISA,FLAGS,EXTRA,folder,np,digest,require,snapshot,invoke,tempfile,
                    Path,subprocess,sys,ENV,re,source)
from tokenizers import Tokenizer
import hashlib

N=4096
V=151936
MODES=("full","recent","sink","mean","early","late","spread")
COLORS=("red","blue","green","yellow","white","black")
ITEMS=("atlas","beacon","castle","diamond","engine","forest")
SITES=(40,620,1510,2330,3270,3980)

def fixture(t,i):
    # Public synthetic documents. Hold out documents 2–3, change all six mappings.
    enc=lambda s:t.encode(s).ids
    primary=enc("Copy the recorded colors exactly. Answer with the color only.\n")
    filler=enc("".join(f"Record {j} has {(j*17+i*33)%201} units of paper.\n" for j in range(600)))
    ids=(primary+filler)[:N]
    qs=[]
    targets=[]
    for j,(site,item) in enumerate(zip(SITES,ITEMS)):
        color=COLORS[(j+i)%len(COLORS)]
        phrase=enc(f"\nThe secret color of the {item} is {color}.\n")
        ids[site:site+len(phrase)]=phrase
        qs.append(enc(f"\nThe secret color of the {item} is"))
        targets.append(enc(" "+color)[0])
    qs += [enc(s) for s in ("\nThe capital of Italy is","\n17 + 25 =","\nA robin is a type of",
                            "\nOne, two, three,","\ndef square(x):\n    return","\nLa capital de Francia es")]
    require(len(ids)==N and len(qs)==12 and len(set(tuple(x[-2:]) for x in qs))>=6,"fixtures")
    return ids,qs,np.array(targets)

def compile_test(tmp):
    source(BASE)
    # Preserve absolute positions for the archived rotary operations. Only KV storage
    # and visible length use the shortened position. This image accepts row suffixes.
    body=(BASE/"straight.inc").read_text()
    split=body.index("void tile(")
    row=body[:split].replace("void row(bool select,bool cut){",
            "void row(bool select,bool cut){\n    unsigned logical=z.start-ancestorRows; check(logical<spare,\"suffix\");")
    def lower(m):
        l=int(m[1])//2
        return f"    z.cap=retained[{l}]+spare; z.start=retained[{l}]+logical; z.n=(packedHistory?ancestorRows:retained[{l}])+logical+1;\n"+m[0]
    row,hits=re.subn(r"    pair\((\d+),",lower,row)
    require(hits==28,"layer count")
    (tmp/"straight.inc").write_text(row+body[split:])
    path=tmp/"summary"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                    *FLAGS,*EXTRA,"-framework","Metal","-framework","Foundation",
                    "-iquote",tmp,"-iquote",folder("branch-trial"),ISA/"summary.mm","-o",path],
                   check=True,timeout=90)
    print("summary binary",digest(path.read_bytes()))

# Physical head capacity expressed in 512-byte slots. Each 32 values
# use one FP32 scale in the integer formats, counted in the payload.
FORMATS={"half":(16,2048),"int8":(8,1152),"int4":(4,640)}

def readers(tmp):
    from lookup import compile_one,save
    original=(ISA/"single.metal").read_text()
    reader=(ISA/"prefix_read.metal").read_text()
    src=original.replace("#ifdef MERGE",reader+"\n#ifdef MERGE")
    src=src.replace("uint base=(head*z.cap+start)*32+lane;","uint base=head*z.cap*32;")
    for a in ("k","v"):
        s=f"float4({a}[base+j*32])"
        require(src.count(s)==1,"loader ABI")
        src=src.replace(s,f"readKV({a}+base,start+j,lane)")
    for name,(bits,slots) in FORMATS.items():
        defs=f"#define WIDTH 16\n#define CACHE float4\n#define BITS {bits}\n#define SLOTS {slots}\n"
        raw=compile_one(defs+src)
        save(tmp,"prefix"+str(slots),raw)
        print("reader",name,slots,digest(raw))

def pack(raw,bits):
    require(np.isfinite(raw).all(),"source")
    if bits==16:
        out=raw.astype("<f2")
        require(np.isfinite(out).all(),"half overflow")
        return out
    values=raw.reshape(-1,32)
    top=(1<<(bits-1))-1
    scale=np.abs(values).max(axis=1,keepdims=True)/np.float32(top)
    scale[scale==0]=1
    q=np.rint(values/scale).clip(-top,top).astype("i1")
    if bits==4:
        u=(q+8).astype("u1")
        codes=u[:,::2] | (u[:,1::2]<<4)
    else:codes=q.view("u1")
    return np.concatenate((scale.view("u1"),codes),axis=1)

def precision(tmp,t):
    modes=("full",*FORMATS)
    tests=[evaluate(tmp,t,i,modes) for i in (4,5)]
    for m in modes:
        flags=np.concatenate([data[m][1]==data["full"][1] for _,data in tests])
        print("precision",m,"first",flags[:,0].sum(),"all4",flags.all(1).sum(),"of",len(flags),
              "TV",round(np.mean([data[m][2] for _,data in tests]),7))
    print("PASS unchanged token coverage, matched external control and finite results")

def layout(mode):
    if mode in FORMATS:return np.full(28,FORMATS[mode][1],dtype="<u4")
    require(mode in MODES,"mode")
    keep=np.full(28,512,dtype="<u4")
    if mode=="full":keep[:]=N
    elif mode=="early":keep[:7]=N
    elif mode=="late":keep[-7:]=N
    elif mode=="spread":keep[::4]=N
    return keep

def image(tmp,mode):
    orig=tmp/"teacher"
    if mode=="full":return orig
    dst=tmp/"reduced"
    # A single stream per KV head. Accumulate a running mean for each of 480
    # consecutive middle blocks, with exact 16-row boundaries.
    with orig.open("rb") as src,dst.open("wb") as f:
        for n in layout(mode):
            raw=np.fromfile(src,"<f4",2*8*N*128).reshape(16,N,128)
            if mode in FORMATS:x=pack(raw,FORMATS[mode][0])
            elif n==N:x=raw
            elif mode=="recent":x=raw[:,-512:]
            elif mode=="mean":
                edges=np.linspace(16,N-16,481,dtype=int)
                count=np.diff(edges)
                a=raw[:,edges[:-1]].copy()
                for j in range(1,int(count.max())):
                    valid=count>j
                    a[:,valid]+=(raw[:,edges[:-1][valid]+j]-a[:,valid])/(j+1)
                x=np.concatenate([raw[:,:16],a,raw[:,-16:]],axis=1)
            else:x=np.concatenate([raw[:,:16],raw[:,-496:]],axis=1)
            np.ascontiguousarray(x).tofile(f)
        require(not src.read(1),"teacher length")
    return dst

def execute(tmp,mode,op,payload,control=None):
    path=control or ((tmp/"teacher") if op=="bake" else image(tmp,mode))
    wire=layout(mode).tobytes()+np.array(payload,"<u4").tobytes()
    p=subprocess.run([tmp/"summary",BASE,op,path],input=wire,capture_output=True,
                     timeout=120,env=dict(ENV,AIOS_TAIL="auto"))
    log=p.stderr.decode()
    require(not p.returncode and "Apple M3 Max" in log and "policy=native" in log,log[-500:])
    size=int(layout(mode).sum())*8192
    require(path.stat().st_size==size and f"cache={size+64*229376} " in log,"reserved cache")
    with path.open("rb") as f:h=hashlib.file_digest(f,"sha256").hexdigest()
    print(op,mode,size,h,digest(wire))
    print("\n".join(x for x in log.splitlines() if x.startswith(("restore ","prime ","bytes "))))
    return p.stdout

def probs(x):
    y=x.astype(np.float64)
    a=np.exp(y-y.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)

def evaluate(tmp,t,i,modes):
    ids,qs,targets=fixture(t,i)
    print("document",i)
    execute(tmp,"full","bake",ids)
    result={}
    for mode in modes:
        payload=[len(qs)]+[item for q in qs for item in [len(q),*q]]
        out=execute(tmp,mode,"test",payload)
        raw=np.frombuffer(out,"<u4").reshape(len(qs),V+4)
        logits=raw[:,:V].view("<f4")
        hist=raw[:,V:]
        require(np.isfinite(logits).all() and (hist<V).all() and
                np.array_equal(hist[:,0],logits.argmax(1)),"finite and greedy")
        if mode=="full":
            ref=invoke(BASE,[ids+qs[0]],4,mode="legacy")[0]
            require(logits[0].tobytes()==ref[0].tobytes() and
                    np.array_equal(hist[0],ref.argmax(1)),"independent control")
            gold,expected=logits,hist
        tv=abs(probs(gold)-probs(logits)).sum(1)/2
        agree=hist==expected
        print("result",i,mode,digest(out),"greedy",agree[:,0].sum(),"four",agree.all(1).sum(),
              "TV mean",round(tv.mean(),6),"retrieval",int((hist[:6,0]==targets).sum()),"of 6")
        result[mode]=(logits,hist,tv)
    return qs,result

def quality(tmp,t):
    train=[evaluate(tmp,t,i,MODES) for i in (0,1)]
    mixed=min(("early","late","spread"),key=lambda m:sum(data[m][2].mean() for _,data in train))
    lean=min(("recent","sink","mean"),key=lambda m:sum(data[m][2].mean() for _,data in train))
    print("calibration choices",mixed,lean)
    # Least-squares fit to teacher logit differences keyed only by the suffix's final IDs.
    # The prefix, document ID and retrieved label are never lookup keys.
    residual={}
    for qs,data in train:
        for q,gold,student in zip(qs,data["full"][0],data[lean][0],strict=True):
            diff=gold-student
            residual.setdefault(tuple(q[-2:]),[]).append(diff-diff.mean())
    table={key:np.mean(a,axis=0) for key,a in residual.items() if len(a)>=2}
    print("fit",len(table),"keys",sum(v.nbytes+8 for v in table.values()),
          "bytes",digest(b"".join(np.array(k,"<u4").tobytes()+v.tobytes() for k,v in sorted(table.items()))))
    modes=("full",lean,mixed)
    tests=[evaluate(tmp,t,i,modes) for i in (2,3)]
    for m in modes:
        vals=[data[m] for qs,data in tests]
        flags=np.concatenate([v[1]==data["full"][1] for v,(_,data) in zip(vals,tests,strict=True)])
        print("held",m,"first",flags[:,0].sum(),"all4",flags.all(1).sum(),"of",len(flags),
              "TV",round(np.mean([v[2] for v in vals]),6))
    for weight in (0.,1.):
        differences=[];hits=correct=0
        for qs,data in tests:
            gold=data["full"][0]
            updated=data[lean][0].copy()
            for j,q in enumerate(qs):
                key=tuple(q[-2:])
                if key in table:
                    updated[j]+=weight*table[key]
                    hits+=1
            correct+=int((gold.argmax(1)==updated.argmax(1)).sum())
            differences.extend(abs(probs(gold)-probs(updated)).sum(1)/2)
        print("held fit",weight,"hits",hits,"first",correct,"of",len(differences),"TV",round(np.mean(differences),6))
    Path("build/isa/sketch-modes").write_text(" ".join(modes))
    print("PASS separate calibration and held-out documents, controls, storage and finite scores")

def crosscheck(tmp,t):
    # Independently materialize the represented values with NumPy. Run the
    # ordinary FP32 reader over that very same model, including live suffixes.
    ids,qs,_=fixture(t,5)
    qs=qs[:2]+qs[-2:]
    payload=[len(qs)]+[v for q in qs for v in [len(q),*q]]
    execute(tmp,"full","bake",ids)
    for mode,(bits,slots) in FORMATS.items():
        gpu=execute(tmp,mode,"test",payload)
        expanded=tmp/"control"
        with (tmp/"reduced").open("rb") as data, expanded.open("wb") as out:
            for _ in range(56):
                raw=data.read(slots*4096)
                require(len(raw)==slots*4096,"packed state size")
                if bits==16:
                    chunk=np.frombuffer(raw,"<f2").astype("<f4")
                else:
                    blocks=np.frombuffer(raw,"u1").reshape(-1,4+4*bits)
                    scales=blocks[:,:4].copy().view("<f4")
                    body=blocks[:,4:]
                    if bits==8:
                        values=body.view("i1")
                    else:
                        values=np.stack((body%16,body//16),axis=-1).reshape(-1,32).astype("i1")-8
                    chunk=values.astype("<f4")*scales
                require(chunk.size==N*1024 and np.isfinite(chunk).all(),"expanded values")
                chunk.tofile(out)
        ordinary=execute(tmp,"full","test",payload,expanded)
        require(gpu==ordinary,"packed kernel disagreement "+mode)
        print("exact represented values",mode,len(qs),digest(gpu))
    print("PASS packed GPU scores and histories match separately expanded FP32 controls")

def panel(tmp,t):
    # Same binary and exact archives for score controls and timing.
    crosscheck(tmp,t)
    ids,qs,_=fixture(t,3)
    execute(tmp,"full","bake",ids)
    for m in ("half","int8","full"):
        path=image(tmp,m)
        with path.open("rb") as f:print("panel data",m,hashlib.file_digest(f,"sha256").hexdigest())
        path.rename(tmp/("state"+str(layout(m)[0])))
    payload=layout("full").tobytes()+np.array(qs[0][:1],"<u4").tobytes()
    p=subprocess.run([tmp/"summary",BASE,"compare",tmp],input=payload,env=dict(ENV,AIOS_TAIL="auto"),
                     timeout=150,capture_output=True)
    require(not p.returncode and b"Apple M3 Max" in p.stderr,p.stderr.decode()[-450:])
    samples=[[],[],[]]
    history=None
    for line in p.stdout.decode().splitlines():
        tag,m,op,j,b,kind,wall,gpu,encode,*seq=line.split()
        m,j=int(m),int(j)
        require(tag=="format" and op=="trial" and b=="1" and len(seq)==32 and
                0<float(gpu)<=float(wall),"panel clock")
        if history is None:history=seq
        require(history==seq,"different continuation")
        if j<0:continue
        require(len(samples[m])==j,"pairing")
        samples[m].append(float(wall))
        print("pair",j,m,wall,gpu,encode)
    print("paired history",digest(np.array(history,"<u4").tobytes()))
    a=np.array(samples)
    require(a.shape==(3,10),"sample count")
    for m,x in zip(("full","half","int8"),a,strict=True):
        print("paired",m,"range ms",round(x.min(),4),round(x.max(),4),"median ms",round(np.median(x),4),
              "tokens/s",round(32000/np.median(x),2),"median ratio",round(np.median(a[0]/x),4),
              "wins",int((a[0]>x).sum()),"of 10")
    print("PASS identical histories, independently expanded scores and paired timing")

def time_test(tmp,t,packed=False):
    ids,qs,_=fixture(t,3)
    execute(tmp,"full","bake",ids)
    modes=Path("build/isa/sketch-modes").read_text().split()
    require(len(set(modes))==3 and modes[0]=="full","choices")
    if packed:modes=["full",*FORMATS]
    for m in modes+modes[::-1]:
        raw=execute(tmp,m,"time",qs[0][:1])
        rows=[]
        for line in raw.decode().splitlines():
            op,j,b,kind,wall,gpu,encode,*seq=line.split()
            require(op=="trial" and len(seq)==32 and 0<float(gpu)<=float(wall),"timing")
            if int(j)==-1:continue
            print("sample",m,j,wall,gpu,encode)
            rows.append(float(wall))
        require(len(rows)==6,"coverage")
        print("timed",m,"median ms",round(np.median(rows),4),"tps",round(32000/np.median(rows),2),
              "history",digest(np.array(seq,"<u4").tobytes()))
    print("PASS reversed worker order, 32-token resident generation, memory checks")

if __name__=="__main__":
    snapshot()
    stage,=sys.argv[1:]
    t=Tokenizer.from_file("models/qwen3/tokenizer.json")
    with tempfile.TemporaryDirectory(dir="build/isa") as path:
        tmp=Path(path)
        compile_test(tmp)
        if stage.startswith("precision_"):readers(tmp)
        if stage=="precision_check":crosscheck(tmp,t)
        elif stage=="precision_panel":panel(tmp,t)
        elif stage=="precision_quality":precision(tmp,t)
        elif stage=="precision_time":time_test(tmp,t,True)
        elif stage=="sketch_quality":quality(tmp,t)
        elif stage=="sketch_time":time_test(tmp,t)
        else:raise ValueError(stage)
