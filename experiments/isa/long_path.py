"""E236–240. Independent microtimings and exact linked deployments."""
from grouped import (ENV,Path,np,require,tempfile,subprocess,digest,record,prompt,snapshot,folder,
                     link,compile_host,program,compile_one,save,invoke)
from straight import FLAGS
from tiles import bench,worker
import sys
from statistics import median

ISA=Path("experiments/isa")

def profile(root,variants=()):
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        exe=Path(tmp)/"cost"
        subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-ffp-contract=off",*FLAGS,
                        "-DAIOS_JOIN_KV","-DAIOS_GROUPED","-DAIOS_QUERY_ROWS","-framework","Metal","-framework","Foundation",
                        "-iquote",root,ISA/"long_cost.mm","-o",exe],check=True)
        wire=np.array(prompt(512)+prompt(4096),"<u4").tobytes()
        print("binary",digest(exe.read_bytes()),"input",digest(wire))
        p=subprocess.run([exe,root,*variants],input=wire,capture_output=True,env=ENV,timeout=180)
        require(not p.returncode,p.stderr.decode()[-800:])
        if variants:
            print(p.stdout.decode())
            return p.stdout.decode()
        stats={}
        for line in p.stdout.decode().splitlines():
            print(line)
            if not line.startswith("cost "):continue
            _,n,t,m,val=line.split()
            if int(t)>=0:stats.setdefault((int(n),int(m)),[]).append(float(val))
        for n in (512,4096):
            print("positions",n,"logical KV bytes",n*28*2*8*128*4,"partial bytes",n//16*28*16*130*4)
            for m,key in enumerate(("all_KV","one_KV","merge_only","tile_attention","tile_projections")):
                values=stats[n,m]
                require(len(values)==6 and min(values)>0,"coverage")
                print("median",n,key,round(median(values),5),"min max",min(values),max(values))
        print("PASS populated KV, synthetic queries, complete dispatch counts and finite final outputs")


def row_sources():
    text="#define CACHE float4\n#define WIDTH 16\n"+(ISA/"single.metal").read_text()
    marker="uint g=i/32,lane=i%32,head=g%z.kv,start=g/z.kv*WIDTH;"
    require(text.count(marker)==1,"SIMD ABI")
    # Preserve the output layout. Change the order of the independent groups.
    contiguous=text.replace(marker,"""uint head=(i/32)/z.parts,part=(i/32)%z.parts;
    uint g=part*z.kv+head,lane=i%32,start=part*WIDTH;""")
    def full(s):
        a=s.index("    #pragma clang loop unroll(full)")
        b=s.index("    out[g*64+lane]")
        body=s[a:b].replace("float4 x=0,y=0;","").replace("float2 mass=0;","")
        return (s[:a]+"    float4 x=0,y=0;float2 mass=0;\n    if(n==WIDTH){\n"+
                body.replace("if(j<n){","{")+"}else{\n"+body+"}\n"+s[b:])
    return {"row_local":contiguous,"row_full":full(text),"row_both":full(contiguous)}

def tile_sources():
    text=(ISA/"attention.metal").read_text()
    def source(rows,fast):
        code=f"#define R {rows}\n#define B 2\n#define EXP2 1\n#define SPLIT 1\n"+text
        if fast:
            mark="j+b*8+localCol+x<=end?"
            require(mark in code,"mask")
            code=code.replace(mark,"(j+15<=z.start+base || j+b*8+localCol+x<=end)?")
        return code
    return {"tile_pair":source(2,False),"tile_mask":source(1,True),"tile_pair_mask":source(2,True)}


def geometry():
    base="#define R 1\n#define B 2\n#define EXP2 1\n#define SPLIT 1\n"+(ISA/"attention.metal").read_text()
    source={f"tile_g{t}":base for t in (64,128,256)}
    mark="for(uint j=start;j<=endKey;j+=B*8)"
    require(base.count(mark)==1,"online loop")
    source["tile_unroll"]=base.replace(mark,"#pragma clang loop unroll_count(2)\n    "+mark)
    # All previous slabs are strictly causal. Only the final 16-key slab
    # can extend past an individual query's current position.
    a=base.index("            float high=peak[a];")
    b=base.index("            high=max(high,simd_shuffle_xor",a)
    mask=base[a:b]
    unmasked=mask.replace("j+b*8+localCol+x<=end?w[a][b].thread_elements()[x]*alpha:-INFINITY",
                          "w[a][b].thread_elements()[x]*alpha")
    require(unmasked!=mask,"mask")
    source["tile_interior"]=base[:a]+"float high=peak[a];\nif(j+15<=end){\n"+unmasked.split(";",1)[1]+"\n}else{\n"+mask.split(";",1)[1]+"\n}\n"+base[b:]
    # Time-adjacent query blocks from the two heads sharing one KV bank.
    old="uint row=(group*(8*R))%count,head=row/z.rows,base=row%z.rows;"
    require(old in base,"group index")
    source["tile_neighbors"]=base.replace(old,"""uint block=group%(count/8);
    uint head=block/(z.rows/4)*2+block%2,base=block/2*8%z.rows;
    uint row=head*z.rows+base;""")
    return source

def screen(root,sources):
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        staging=Path(tmp)
        for name,source in sources.items():
            raw=compile_one(source)
            save(staging,name,raw)
            print("variant",name,digest(raw))
        link(staging,root)
        (staging/"straight.inc").hardlink_to(root/"straight.inc")
        log=profile(staging,list(sources))
        mode=3 if next(iter(sources)).startswith("tile_") else 0
        for n in (512,4096):
            data={}
            for line in log.splitlines():
                if not line.startswith(f"sweep {n} {mode} "):continue
                _,_,_,t,key,val=line.split()
                require(len(data.setdefault(key,[]))==int(t),"trial")
                data[key].append(float(val))
            ref=np.array(data["reference"])
            require(len(ref)==8,"control")
            for name,row in data.items():
                require(len(row)==8,"timings")
                print("summary",n,name,"median GPU ms",median(row),"paired speedup",
                      round(median(ref/row),4),"wins",int(sum(ref>row)),"of 8")
        print("PASS warm same-worker paired trials and exact last-layer outputs")

def tune(root):
    log=profile(root,["tune"])
    data={}
    for line in log.splitlines():
        if not line.startswith("tune "):continue
        _,n,mode,t,g,val=line.split()
        if int(t)<0:continue
        rows=data.setdefault((int(n),int(mode)),{}).setdefault(int(g),[])
        require(len(rows)==int(t),"tune order")
        rows.append(float(val))
    require(len(data)==5,"tuning coverage")
    for (n,mode),samples in data.items():
        ref=np.array(samples[32 if mode==3 else 128])
        for g,rows in samples.items():
            require(len(rows)==8,"repetitions")
            print("shape",n,mode,g,"median ms",round(median(rows),5),"paired",
                  round(median(ref/rows),4),"wins",int(sum(ref>rows)))
    print("PASS loaded archive workgroup screen")


def candidate(base):
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="long-")).resolve()
    link(root,base)
    for name in ("groups.json","straight.inc"):
        (root/name).hardlink_to(base/name)
    raw=compile_one(row_sources()["row_full"])
    save(root,"fullSegments",raw)
    print("new segment archive",digest(raw))
    compile_host(root,["-DAIOS_JOIN_KV","-DAIOS_GROUPED","-DAIOS_LONG_SCHEDULE"])
    return root

def confirm(base):
    from gap_graph import command,fingerprint
    fingerprint()
    root=candidate(base)
    # Include a 512-key split, the short-kernel switch, an old partial tail,
    # both sides of a matrix tile and a second visit after a longer request.
    rng=np.random.default_rng(240)
    sizes=(4096,512,21,1,31,32,33,127,128,129,255,256,257,511,513,1020,1024,1025,2048,4079,21)
    cases=[prompt(n) if n in (4096,2048,512,21) else rng.integers(2,120000,n).tolist() for n in sizes]
    gold=invoke(base,cases,8)
    output=invoke(root,cases,8)
    failures=[n for n,a,b in zip(sizes,gold,output,strict=True) if a.tobytes()!=b.tobytes()]
    print("audit lengths",sizes,"failures",failures,"scores",digest(output.tobytes()))
    require(not failures,"linked score gate")
    # A full bounded continuation checks terminal decode positions and cache carry.
    for image in (base,root):
        scores=invoke(image,[prompt(4096)],64)
        print("4096+64",digest(scores.tobytes()))
        if image==base:reference=scores
        else:require(reference.tobytes()==scores.tobytes(),"long score gate")
    print("PASS all 232 full vocabulary rows")
    snapshot()
    names={"grouped":worker(base),"selected":worker(root),
           "llama":command("default"),"llama32":command("auto32")}
    lengths=(4096,512,2048,21)
    t=bench(names,[prompt(n) for n in lengths],32,iterations=6,pause=.25)
    for n in lengths:
        x=np.asarray(t[n,"selected"])[:,:3]
        for key in ("grouped","llama","llama32"):
            y=np.asarray(t[n,key])[:,:3]
            print("ratio",n,key,"over selected first decode wall",*np.median(y/x,axis=0).round(4),
                  "selected wins",*(x<y).sum(axis=0),"of 6")
    Path("build/isa/long-candidate").write_text(str(root)+"\n")
    print("PASS paired long-context worker confirmation")


def controls(base):
    """Disentangle the external storage precision from its converting attention path."""
    from gap_graph import command,fingerprint,placement,payload
    fingerprint()
    root=folder("long-candidate")
    ids=prompt(4096)
    for key in ("default","auto32","off16","off32"):
        cmd,env=command(key,True)
        p=subprocess.run(cmd,env=env,input=payload(key,ids,2),capture_output=True,timeout=90)
        require(p.returncode==0,p.stderr.decode()[-300:])
        msg=p.stderr.decode()
        placement(key,msg,True)
        ops=[l for l in msg.splitlines() if l.startswith("graph ")]
        for line in ops:print(key,line)
        require(len(p.stdout)==2*151936*4 and np.isfinite(np.frombuffer(p.stdout,"<f4")).all(),"scores")
        require(any("CPY f32" in l and "f16" in l and "calls=56" in l for l in ops)==(key=="auto32"),
                "unexpected conversion graph")
    # Use a new prefix with the same extent and suffix, and compare histories again.
    ids[:4]=[42,15,17,19]
    names={"grouped":worker(base),"selected":worker(root),"llama":command("default"),
           "off16":command("off16"),"off32":command("off32")}
    times=bench(names,[ids],32,iterations=4,pause=.5)
    for lhs,rhs in (("grouped","selected"),("off32","off16"),("off16","llama"),("selected","llama")):
        a,b=(np.array(times[4096,x])[:,:3] for x in (lhs,rhs))
        print("paired",lhs,"minus",rhs,"first decode wall ms",*np.median(a-b,axis=0).round(3),
              "ratios",*np.median(a/b,axis=0).round(4),"right wins",*(a>b).sum(axis=0),"of 4")
    print("PASS external graph checks and repeat at 4096")

if __name__=="__main__":
    snapshot()
    root=folder("grouped")
    stage=sys.argv[1]
    if stage=="long_cost":profile(root)
    elif stage=="long_kv":screen(root,row_sources())
    elif stage=="long_tile":screen(root,tile_sources())
    elif stage=="long_geometry":screen(root,geometry())
    elif stage=="long_tune":tune(root)
    elif stage=="long_confirm":confirm(root)
    elif stage=="long_controls":controls(root)
    else:raise ValueError(stage)
    snapshot()
