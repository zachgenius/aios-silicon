"""E187–189. Lower validated linked actions to direct calls in a separate deployment."""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from causal_pack import GRAPH,save,compile_one,assemble,folder,digest,check
from simd import kernels,FMA,REDUCE,PRODUCT

FLAGS=["-DAIOS_"+x for x in ("STRICT_WINDOW","ONLINE","SINGLE","SCHEDULED","ENCODE_CLOCK","STRAIGHT")]


def linked(root,tile):
    name="tileOps" if tile else "decodeOps"
    code=(root/"window.inc").read_text().split(name+"[]=")[1].split(";")[0]
    check(re.fullmatch(r"\{\{\d+,\d+,\d+\}(?:,\{\d+,\d+,\d+\})*\}",code),"action syntax")
    actions=[tuple(map(int,r.split(","))) for r in re.findall(r"{([\d,]+)}",code)]
    table=(root/("prefill.inc" if tile else "graph.inc")).read_text().split("Call calls[]=")[1].split(";")[0]
    record=r"\{\d+,\d+,\d+,\d+,\{\d+,\d+,\d+,\d+,\d+\}\}"
    check(re.fullmatch(r"\{\s*"+record+"(?:,"+record+r")*\s*\}",table),"call syntax")
    calls=[tuple(map(int,r.replace("{","").split(",")))
           for r in re.findall(r"{(\d+,\d+,\d+,\d+,{[\d,]+)}}",table)]
    check(len(actions)==len(calls)>0 and all(len(r)==9 for r in calls),"linked table")
    # ICB spans can skip many calls in a single compiler iteration.
    # Check their entire ABI before coalescing any of them.
    for action,call in zip(actions,calls,strict=True):
        check(len(action)==3,"action ABI")
        if action[0]==0:check(1<=call[2]<=3 and call[3]>0,"ordinary ABI")
    return actions,calls


def body(root,tile,join,reuse,group=None,*,direct_w=False,slots=None):
    name="tileOps" if tile else "decodeOps"
    actions,calls=linked(root,tile)
    end=max(i for i,a in enumerate(actions) if a[0]==1)+1
    cut=int(re.search(r"blockEnd=(\d+)",(root/"strict.inc").read_text())[1]) if not tile else -1
    check(tile or 0<cut<end,"cut")
    code=["void tile(bool select){" if tile else "void row(bool select,bool cut){"]
    j=space=0
    counts=Counter()
    def emit(line):
        code.append("    "+line+";")
    while j<len(calls):
        if j==cut:emit("if(cut)return")
        if j==end:emit("if(!select)return")
        op,m,k=actions[j]
        p,n,num,threads,a,b,c,d,y=calls[j]
        counts[op]+=1
        if op==0:
            if reuse and not tile:
                stop=j+1
                while stop<len(calls) and stop not in (cut,end) and actions[stop][0]==0:stop+=1
                emit(f"replay({j},{stop-j})")
                counts["recorded"]+=stop-j
                j=stop
                continue
            pipes="pre" if tile else "step"
            emit(f"ordinary<{num}>(w.{pipes}[{p}],{threads},{a},{b},{c},{y})")
        elif op==1:
            if join:
                check(j+1<len(calls) and j+1 not in (end,cut) and actions[j+1][0]==1 and
                      actions[j+1][1]!=m and calls[j+1][1]==n,"independent appends")
                emit(f"pair({m},{b},{actions[j+1][1]},{calls[j+1][5]})")
                j+=1
            else:emit(f"put({m},{b})")
        elif op==2:
            check(j+2<len(calls) and [s[0] for s in actions[j+1:j+3]]==[3,4] and
                  not j<cut<=j+2 and not j<end<=j+2,"attention")
            emit(f"attend<{str(tile).lower()}>({a},{m},{actions[j+2][1]},{calls[j+1][5]},{calls[j+2][8]})")
            j+=2
        elif op==5:
            check(tile and m and k and not (m%32 or k%32),"projection")
            slot="" if slots is None else f",{slots[m,k]}"
            product=f"product<projectionLayout[{j}]{slot}>({m},{k},{a},{b if direct_w else space},{y})"
            if group and j in group:
                index,offset=group[j]
                kernel,_,argc,size,x0,b1,c1,_,dest=calls[j+1]
                check(j+1!=end and actions[j+1][0]==0 and x0==y and argc in (1,2,3),"consumer")
                code.append(f"    if(auto future=w.ahead->consume(z.start,{index})){{")
                emit(f"bind(0,future,{offset})")
                if argc>=2:emit(f"bind(1,w.data,{b1})")
                if argc>=3:emit(f"bind(2,w.data,{c1})")
                emit(f"bind(4,w.data,{dest})")
                emit(f"dispatch(w.pre[{kernel}],{size})")
                code.append("    }else{")
                emit(product)
                emit(f"ordinary<{argc}>(w.pre[{kernel}],{size},{x0},{b1},{c1},{dest})")
                code.append("    }")
                j+=1
                counts[0]+=1
            else:emit(product)
            space+=m*k*2
        elif op==6:
            check(tile and m==n,"tail")
            emit(f"tail({n},{a},{y})")
        else:
            raise ValueError("unsupported action")
        j+=1
    emit("choose("+("pp::" if tile else "")+"outputs[0].off)")
    code.append("}")
    check("    if(!select)return;" in code and (tile or "    if(cut)return;" in code),"missing boundary")
    print(name,"calls",len(calls),"cuts",cut,end,"packed",0 if direct_w else space,"lowered",dict(counts))
    return "\n".join(code)+"\n"


def indirect(root):
    def build(src):
        with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
            srcfile=Path(tmp)/"stage.metal"
            dst=Path(tmp)/"stage.archive"
            srcfile.write_text(src)
            subprocess.run(["build/isa/probe_icb","build",srcfile,dst],timeout=45,check=True)
            return dst.read_bytes()
    for i,src in kernels(root/"graph.inc"):
        raw=build(src)
        save(root,"step"+str(i),raw)
        if FMA in src and REDUCE in src:
            result,regs,code=assemble(raw,build(src.replace(REDUCE,PRODUCT)))
            save(root,"nativestep"+str(i),result)
            print("indirect",i,regs,code.hex())


def compile_host(root,extra):
    cmd=["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc","-Wl,-dead_strip",
         *FLAGS,*extra,"-framework","Metal","-framework","Foundation","-iquote",root,
         GRAPH/"window.mm","-o",root/"window"]
    subprocess.run(cmd,check=True,timeout=180)
    raw=(root/"window").read_bytes()
    check(b"newLibraryWithSource:" not in raw and b"kernel void " not in raw,"runtime source")
    print("binary",len(raw),digest(raw))


def main(name):
    check(name in ("straight","reused","joined"),"build")
    base=folder("scheduled")
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix=name+"-")).resolve()
    reuse=name=="reused"
    join=name=="joined"
    for p in base.iterdir():
        if reuse and p.stem.startswith(("step","nativestep")):continue
        if p.suffix in (".archive",".metallib",".inc") or p.name in ("data.bin","counts.txt","manifest.json"):
            (root/p.name).hardlink_to(p)
    code="".join(body(root,t,join,reuse) for t in (False,True))
    print("straight bytes",len(code),digest(code.encode()))
    (root/"straight.inc").write_text(code)
    flags=[]
    if reuse:
        indirect(root)
        flags.append("-DAIOS_REUSE")
    if join:
        raw=compile_one(Path(__file__).with_name("join_cache.metal").read_text())
        save(root,"joined",raw)
        print("joined",digest(raw))
        flags.append("-DAIOS_JOIN_KV")
    compile_host(root,flags)
    Path("build/isa",name).write_text(str(root)+"\n")
    print("PASS",name,"host generated from linked tables")


if __name__=="__main__":
    main(sys.argv[1])
