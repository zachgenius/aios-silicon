"""Compile the sequence IR into bounded M3 Max indirect programs."""
from hashlib import sha256
from pathlib import Path
import json
import tempfile

import torch
from dense_graph import archive_kernels
from emit import build, MATH
from hybrid_original import original, SOURCE
from hybrid_schedule import emit_schedule
from ir import check, MAX_BYTES
from memory import padded, place
from readers import readers
from resident_build import bindings
from sequence_ir import analyze
from sequence_plan import capture
from sequence_metal import rows, paired_rows, state_kernel, metal
from tile_build import BASE, CONTROL


def layout(order,token,n,base):
    spans={token.slot:(-1,-1)}
    sizes={token.slot:padded(n*token.size)}
    last=set()
    for j,r in enumerate(order):
        for x in r.inputs:
            if x.slot in spans:
                spans[x.slot]=(spans[x.slot][0],j)
        for y in r.outputs:
            spans[y.slot]=(j,j)
            if r.kind=="last":
                last.add(y.slot)
            sizes[y.slot]=padded(y.size*(1 if y.slot in last else n))
    end,offsets=place(spans,sizes,sorted(spans,key=lambda s:(-sizes[s],s)))
    active=[]
    for s,(a,b) in sorted(spans.items(),key=lambda item:item[1]):
        active=[z for z in active if spans[z][1]>=a]
        off=offsets[s]
        check(off%256==0 and 0<=off<=end-sizes[s] and all(
            off+sizes[s]<=offsets[z] or offsets[z]+sizes[z]<=off for z in active),
            "sequence allocation")
        active.append(s)
    return base+end,{s:base+v for s,v in offsets.items()},last


def lift_shader(g,r,n):
    # Scalar fused expressions and normalizations have flat FP32 ports.
    # Shift each activation to its row and broadcast immutable operands.
    src,threads=r.shader
    marker="uint i [[thread_position_in_grid]]){"
    check(src.count(marker)==1 and 0<threads*n<2**32,"element entry")
    check("simd_" not in src or threads%32==0,"SIMD row boundary")
    prefix=f"uint gid [[thread_position_in_grid]]){{uint rowIndex=gid/{threads}u,i=gid%{threads}u;"
    for j,v in enumerate(r.inputs+r.outputs):
        check(v.dtype=="float32" and v.count*n<2**32,"row extent")
        if v.slot not in g.constants:
            prefix+=f"p{j}+=rowIndex*{v.count}u;"
    return src.replace(marker,prefix),threads*n


def program(g,links,order,token,logits,n,dense,fused,plan,kernels,live=False,parallel=False,*,regions=None,tile=None,width=4,matrix_ids=None,pair=False):
    if regions is None:
        check(n in (32,64) and (n==32 or fused),"bounded sequence length")
    else:
        check(live and parallel and fused and n in (2,4,8,16,32,64),"lifted prompt")
    stride,_,_,loc=bindings(g,links,1)
    state={g.inputs["0/"+name].slot:loc[next(i for i,(_,_,y,_) in enumerate(g.calls)
           if y==g.outputs["0/"+key])][4]-stride for name,key in links.items()}
    slots=plan["slots"]
    base=plan["arena_bytes"]
    end,offsets,last=layout(order,token,n,base)
    code=[]
    matrices=0
    def mem(v,t=0):
        if v.slot in g.constants or v.slot==logits.slot:
            return slots[v.slot]["offset"]
        return offsets[v.slot]+(0 if v.slot in last else t*v.size)
    def emit(src,threads,args,private=()):
        shader=src if isinstance(src,int) else kernels.setdefault(src,len(kernels))
        mask=sum(1<<j for j in private)
        addrs=",".join("SIZE_MAX" if off is None else str(off) for off in args+[None]*(8-len(args)))
        check(len(args)<=8 and all(o is None or (0<=o<(stride*2 if j in private else MAX_BYTES)
              and o%4==0) for j,o in enumerate(args)),"binding alignment")
        code.append(f"{{{shader},{threads},{mask},{{{addrs}}}}}")
    def scalar(i,args,out,private=()):
        emit(-1-i,0,args+[None]*(4-len(args))+[out],private)
    low=2 if regions is not None else 7
    guard=f"t->n<{low} || t->n>{n}" if live else f"t->n!={n}"
    emit(f"""(device Tape* t [[buffer(0)]],device uint2* ranges [[buffer(1)]],
        device long* ids [[buffer(2)]],device atomic_uint* err [[buffer(8)]],
        uint i [[thread_position_in_grid]]){{
        if({guard}){{bad(err);return;}}
        ids[i]=i<t->n?t->prompt[i]:0;
        if(i+1<t->n)ranges[i]=uint2(0,t->commands);
        if(!i){{t->enabled=t->n-1;t->seen=t->n;}}
    }}""",n,[None,None,mem(token)])
    high=end
    selected={}
    def final_row(x):
        nonlocal high
        if not live or x.slot in last or x.slot in g.constants:
            return mem(x,n-1)
        if x.slot not in selected:
            # Only values crossing into a final-only consumer need row
            # selection. The separate scratch survives all such consumers.
            selected[x.slot]=high
            size=x.size
            src,threads=metal(["uchar","uchar"],
                f"p1[i]=p0[(tape->n-1)*{size}+i];",size,True)
            emit(src,threads,[mem(x),high])
            high+=padded(size)
        return selected[x.slot]
    paired=0
    skip=-1
    for j,r in enumerate(order):
        if j==skip:continue
        if pair and dense and j+1<len(order):
            joined=paired_rows(g,r,order[j+1],n,slots,tile,mem)
            if joined:
                emit(*joined)
                paired+=1
                matrices+=2
                skip=j+1
                continue
        if getattr(r,"shader",None):
            check(regions is not None and r.kind in ("last","rows"),"lifted expression")
            if r.kind=="last":
                args=[final_row(x) for x in r.inputs]
                src,threads=r.shader
            else:
                args=[mem(x) for x in r.inputs]
                src,threads=lift_shader(g,r,n)
            emit(src,threads,args+[mem(y) for y in r.outputs])
        elif r.kind=="last":
            scalar(r.ops[0],[final_row(x) for x in r.inputs],mem(r.outputs[0]))
        elif r.kind=="rows":
            src,threads,mm=rows(g,r,n,slots,dense,tile=tile,width=width)
            matrices+=mm
            emit(src,threads,[mem(x) for x in r.inputs]+[None]*(4-len(r.inputs))+[mem(r.outputs[0])])
            if mm and matrix_ids is not None:
                matrix_ids.add(kernels[src])
        elif r.kind=="column" and not fused:
            # Explicit control. Run the original primitive operations, including
            # the reduction reading the new state, before the next update.
            scratch={}
            cursor=end
            for i in r.ops[:-1]:
                y=g.calls[i][2]
                if y!=r.new:
                    scratch[y.slot]=cursor
                    cursor+=padded(y.size)
            high=max(high,cursor)
            for t in range(n):
                for i in r.ops:
                    _,args,y,_=g.calls[i]
                    private=[]
                    def at(x,j):
                        if x.slot in (r.old.slot,r.new.slot):
                            private.append(j)
                            return state[r.old.slot]+((t+(x.slot==r.new.slot))%2)*stride
                        if x.slot in scratch:
                            return scratch[x.slot]
                        return mem(x,t)
                    scalar(i,[at(x,j) for j,x in enumerate(args)],at(y,4),private)
        else:
            region=r if regions is None else regions[r.old.slot]
            src,threads=state_kernel(g,region,n,stride,live,parallel)
            args=[mem(x) for x in (*r.inputs,*r.outputs)]
            emit(src,threads,args+[state[r.old.slot]],[len(args)])
    check(len(code)+2<=8192 and high<=MAX_BYTES,"command or memory budget")
    print("rows",n,"matrix contractions",matrices,"fused",fused,"commands",len(code)+2,
          "sequence workspace bytes",high-base)
    if pair:print("paired",n,paired,"projection pairs")
    check(bool(matrices)==dense,"missing contraction")
    return high,"constexpr Command code"+str(n)+"[]={\n"+",\n".join(code)+"};\n"


def verify(g,links):
    # Rebuild offline to verify schedule, addresses, packed checkpoint and
    # scalar shaders against the E340 fallback before sharing any code.
    with tempfile.TemporaryDirectory(dir=BASE) as d:
        tmp=Path(d)/"image"
        build(g,tmp,SOURCE,archive=True,resident_replay=True)
        emit_schedule(tmp,g,links)
        for name in ("schedule.inc","graph.inc","memory.json"):
            check((tmp/name).read_bytes()==(CONTROL/name).read_bytes(),"E340 drift "+name)
        for f in tmp.glob("*.metallib"):
            check(f.read_bytes()==(CONTROL/f.name).read_bytes(),"scalar library drift")
        print("matched E340 schedule, constants, layouts and scalar Metal libraries")


@torch.no_grad()
def main(live=False):
    torch.set_num_threads(4)
    g,links=capture(original())
    order,token,logits=analyze(g,links)
    root=Path(tempfile.mkdtemp(dir=BASE,prefix="sequence-")).resolve()
    plan=json.loads((CONTROL/"memory.json").read_text())
    prior=Path((BASE/"tile4-compact").read_text().strip())
    for f in ("graph.inc","resident.inc","schedule.inc","memory.json"):
        check((prior/f).read_bytes()==(CONTROL/f).read_bytes(),"tile drift")
    kernels={}
    plans={}
    if live:
        for parallel,key in enumerate(("flex","parallel")):
            builds=[program(g,links,order,token,logits,n,True,True,plan,kernels,True,parallel)
                    for n in (32,64)]
            plans[key]=max(v for v,_ in builds),"".join(code for _,code in builds)
    for dense in (() if live else (False,True)):
        for fused in (False,True):
            key=("matrix" if dense else "panel")+("-scan" if fused else "-steps")
            builds=[program(g,links,order,token,logits,n,dense,fused,plan,kernels)
                    for n in ((32,64) if fused else (32,))]
            plans[key]=max(v for v,_ in builds),"".join(code for _,code in builds)
    verify(g,links)
    tape=Path(__file__).with_name("replay.hpp").read_text().split('R"MSL(',1)[1]
    layout=tape[tape.index("struct Tape"):tape.index("kernel void choose")]
    msl=["#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;",
         "inline void bad(device atomic_uint* e){atomic_store_explicit(e,1u,memory_order_relaxed);}",
         MATH,readers(True)+layout]
    msl+=[f"kernel void k{idx}"+src for src,idx in kernels.items()]
    print("archiving",len(kernels),"shared kernels",root)
    hashes=archive_kernels(root,msl,name_prefix="seq",indirect=True)
    for key,(allocation,code) in plans.items():
        p=root/key
        p.mkdir()
        for src in (prior,root):
            for f in src.iterdir():
                if f.suffix in (".archive",".metallib",".inc",".bin",".json"):
                    (p/f.name).symlink_to(f)
        header=(f"constexpr size_t allocation={allocation},kernelCount={len(kernels)};\n"+
                ("#define AIOS_SEQUENCE_64 1\n" if live or key.endswith("-scan") else "")+
                ("#define AIOS_SEQUENCE_VARIABLE 1\n" if live else "")+code)
        (p/"sequence.inc").write_text(header)
        info=dict(source=sha256(header.encode()).hexdigest(),archives=hashes)
        (p/"sequence.json").write_text(json.dumps(info,indent=2)+"\n")
        print("image",key,info["source"])
    (BASE/("sequence-live" if live else "sequence-image")).write_text(str(root)+"\n")
    print("PASS sequence archives and scalar fallback verification")


if __name__=="__main__":
    main()
