"""E252–257. Compile strict branch grids, then compare against the original worker."""
from collections import Counter
from pathlib import Path
import re,sys,json,subprocess,tempfile
from lookup import (ISA,FLAGS,EXTRA,source,folder,linked,require,snapshot,record,compile_one,save,
                    digest,np,prompt,ENV)
from grouped import invoke

BASE=folder("long-candidate")
SEEDS=[0,151935,19,32,1432,2478,341,1024]

def plan(root):
    source(BASE)
    ops=[]
    report={}
    for tile in (False,True):
        name="prefill" if tile else "graph"
        code=(BASE/(name+".inc")).read_text()
        inputs=[int(x) for x in re.findall(r"{(\d+),\d+}",code.split("IO inputs[]=")[1].split("outputs[]=")[0])]
        const=int(re.search(r"weights=(\d+)",code)[1])
        require(len(inputs)==59,"input ABI")
        # Include the causal mask and the implicit preexisting content of in-place stores.
        live=dict(zip(inputs,["T","P","M"]+["H"]*56))
        actions,calls=linked(BASE,tile)
        rows=[]
        for i,((op,x,_),c) in enumerate(zip(actions,calls,strict=True)):
            tags=set()
            for addr in c[4:4+c[2]]:
                if addr>=const:tags.update(live[addr])
            if op==1:
                require(c[-1]==inputs[3+x],"state edge")
                tags.add("H")
            require(op in range(7) and c[-1]>=const,"operation")
            dep=live[c[-1]]="".join(sorted(tags))
            rows.append((i,op,dep,x if op in (1,2,4) else None))
        require("H" in rows[-1][2] and "T" in rows[-1][2],"output history")
        report[name]=rows
        print("dependencies",name,len(rows),dict(Counter(r[2] for r in rows)))
        if tile:continue
        pitch=int(re.search(r"stateBase=(\d+)",code)[1])-const
        native=list(map(int,(BASE/"strict.inc").read_text().split("stepNative[]={")[1].split("}")[0].split(",")))
        i=slot=0
        while i<len(calls):
            op,x,_=actions[i]
            c=calls[i]
            require(const<=c[-1] and (op!=0 or c[-1]+4*c[1]<=const+pitch),"scratch")
            if op==0:
                mask=sum(1<<j for j,a in enumerate(c[4:4+c[2]]) if a>=const)
                ops.append((i,native[c[0]],mask,0))
                i+=1
            else:
                require([a[:2] for a in actions[i:i+5]]==[(1,slot),(1,slot+1),(2,slot),(3,0),(4,slot+1)]
                        and calls[i+2][5]==inputs[3+slot] and calls[i+4][5]==inputs[4+slot],"causal block")
                ops.extend([(i,2,0,slot),(i+2,3,0,slot)])
                i+=5
                slot+=2
        require(slot==56 and sum(k==1 for _,k,_,_ in ops)==197 and pitch%16==0,"lowering")
    inc="struct BranchOp {unsigned call,kind,mask,slot;};\nconstexpr BranchOp program[]={\n"
    inc+="".join("    {%u,%u,%u,%u},\n"%a for a in ops)+"};\n"
    (root/"fan.inc").write_text(inc)
    (root/"dependencies.json").write_text(json.dumps(report))
    print("plan",len(ops),pitch,digest(inc.encode()),digest((root/"dependencies.json").read_bytes()))
    return pitch//16

def compile_tool(root):
    from grouped import link
    link(root,BASE)
    for name in ("groups.json","straight.inc"):(root/name).hardlink_to(BASE/name)
    pitch=plan(root)
    body=(ISA/"branch.metal").read_text()
    # Keep E240's exact segment reduction tree, replacing only the row offsets.
    merge=(ISA/"single.metal").read_text().split("#else")[0]+"\n#endif\n"
    merge=merge.replace("uint i [[thread_position_in_grid]]){",
                       "uint2 id [[thread_position_in_grid]]){uint i=id.x;input+=id.y*z.k;out+=id.y*PITCH;")
    for name,defs,src in (("branchPut","APPEND",body),("branchOne","FAN 1",body),
                          ("branchTwo","FAN 2",body),("branchMerge","MERGE",merge)):
        raw=compile_one(f"#define PITCH {pitch}\n#define {defs}\n"+src)
        save(root,name,raw)
        print(name,digest(raw))
    exe=root/"branch"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                    *FLAGS,*EXTRA,"-framework","Metal","-framework","Foundation",
                    "-iquote",root,"-iquote",BASE,ISA/"branch.mm","-o",exe],check=True,timeout=120)
    print("branch binary",digest(exe.read_bytes()))

def run(root,n,b,k,mode,archive=None):
    ids=prompt(n)
    wire=np.array([n,b,k,*ids,*SEEDS[:b]],"<u4").tobytes()
    print("run",mode,n,b,k,digest(wire),digest((root/"branch").read_bytes()))
    p=subprocess.run([root/"branch",archive or root,mode],input=wire,capture_output=True,timeout=160,
                     env=dict(ENV,AIOS_TAIL="auto"))
    log=p.stderr.decode()
    require(not p.returncode and "Apple M3 Max" in log and "policy=native" in log,log[-550:])
    print("\n".join(s for s in log.splitlines() if s.startswith(("prime ","bytes "))))
    if mode=="scores":
        gold=invoke(BASE,[ids+[x] for x in SEEDS[:b]],k)
        arr=np.frombuffer(p.stdout,"<f4").reshape(3,1 if b==1 else 3,b,k,151936)
        require(np.isfinite(arr).all(),"finite")
        for j,trial in enumerate(arr):
            target=gold[::-1] if j==1 else gold
            for m,a in enumerate(trial):
                require(a.tobytes()==target.tobytes(),f"score mismatch {j} {m} {np.max(abs(a-target))}")
        print("exact score rows",arr.size//151936,digest(gold.tobytes()))
        return
    lines=p.stdout.decode().splitlines()
    clocks={}
    hist=None
    for line in lines:
        label,r,count,m,wall,gpu,encode,*seq=line.split()
        require(label=="trial" and int(count)==b and len(seq)==b*k,"coverage")
        if hist is None:hist=seq
        require(hist==seq,"trajectory")
        if int(r)<0:continue
        v=np.array(list(map(float,(wall,gpu,encode))))
        require(np.isfinite(v).all() and min(v)>0 and v[0]>=v[1] and v[0]>=v[2],"clock")
        group=clocks.setdefault(int(m),[])
        require(len(group)==int(r),"pair order")
        group.append(v)
        print("trial",n,b,k,m,r,wall,gpu,encode)
    print("history",digest(np.array(hist,"<u4").tobytes()))
    if mode=="time":
        require(set(clocks)==({0,1,2} if b>1 else {0}) and all(len(t)==6 for t in clocks.values()),"panel")
        for m in sorted(clocks):
            a=np.array(clocks[m])
            v=np.median(a,axis=0)
            print("summary",n,b,k,m,*v.round(4),"branch tokens/s",round(b*k*1000/v[0],2),
                  "paired vs serial",round(np.median(np.array(clocks[0])[:,0]/a[:,0]),4))
        if b>1:
            d=np.array(clocks[1])-np.array(clocks[2])
            print("paired sharing saved",*np.median(d,axis=0).round(4),"wins",*(d>0).sum(axis=0))

def main(stage):
    snapshot()
    if stage=="branch_check":
        root=Path(tempfile.mkdtemp(dir="build/isa",prefix="branch-")).resolve()
        compile_tool(root)
        for n,b,k in ((256,2,3),(768,4,5),(4096,8,8)):
            run(root,n,b,k,"scores")
        for args in ([0,8,8],[256,3,4],[256,8,9],[32768,2,1],[256,2,1]+[0]*256+[1,151936]):
            p=subprocess.run([root/"branch",root,"scores"],input=np.array(args,"<u4").tobytes(),
                             capture_output=True,timeout=10)
            require(p.returncode==1 and not p.stdout and p.stderr.strip() in (b"request bounds",b"seed"),"bounds")
        Path("build/isa/branch-trial").write_text(str(root)+"\n")
        print("PASS prefix immutable, serial, independent, paired, permutation, replay, bounds")
    elif stage=="branch_time":
        root=folder("branch-trial")
        run(root,4096,1,8,"solo")
        for b in (2,4,8):run(root,4096,b,8,"time")
        print("PASS one submission per expansion, six matched pairs per width")
    else:raise ValueError(stage)

if __name__=="__main__":main(sys.argv[1])
