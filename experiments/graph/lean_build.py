"""E401. Lower prefix broadcast and recurrent state updates to one bank per row."""
from pathlib import Path
import json
import os
import torch

from dense_graph import archive_kernels
from depth_build import guard,selector
from emit import MATH
from ir import check,MAX_BYTES
from lean_plan import plan,reuse_column,reuse_counter
from memory import padded
from phase_build import digest
from readers import readers
from resident_build import bindings
from sequence_paths import image
from sibling_build import spread,WIDTH
from step_build import layout,program
from step_chain import chains
from step_plan import capture,original
from tile_build import kernel


def save_field(n,pitch,scratch):
    # Copy every active row's old field before writing any of its elements.
    return f"""(device const uint4* src [[buffer(0)]],device uint4* dst [[buffer(1)]],
                device const uint* done [[buffer(9)]],uint i [[thread_position_in_grid]]){{
        uint row=i/{n//16}u, col=i%{n//16}u;
        if(!done[row])dst[row*{scratch//16}u+col]=src[row*{pitch//16}u+col];
    }}"""


def audit(pitch,stride):
    # Debug only. A stopped row keeps its last two versions in the export.
    return f"""(device const uint4* rows [[buffer(0)]],device uint4* frames [[buffer(1)]],
        device const Result* result [[buffer(2)]],constant uint4& q [[buffer(3)]],
        uint i [[thread_position_in_grid]]){{
        uint row=i/{stride//16}u,col=i%{stride//16}u;
        if(result[row].tape.count==q.x)
            frames[row*q.y+q.z+col]=rows[row*{pitch//16}u+col];
    }}"""


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    root=image("narrow")
    mem=json.loads((root/"memory.json").read_text())
    slots=mem["slots"]
    g,links=capture(original())
    helpers={}
    (_,units,token,logits),=chains(g,links,slots,helpers)
    scalar={}
    high,code=program(g,links,units,token,logits,mem,scalar)
    header=f"constexpr size_t allocation={high},kernelCount={len(scalar)};\n"+code
    check(header==(root/"step.inc").read_text(),"feedback drift")
    state,table,end=layout(g,links,units,token,logits,mem)
    stride,*_=bindings(g,links,1)
    base=mem["arena_bytes"]
    io=stride+end-base
    pitch=io+padded(logits.size)
    check(token.size==8 and all(token not in u.inputs for u in units[-1:]) and
          units[-1].outputs==(logits,),"token and score alias")
    events=[]
    for u in units:
        reads=[(state[v.slot],padded(v.size)) for v in u.inputs if state.get(v.slot,stride)<stride]
        writes=[(state[v.slot]-stride,padded(v.size)) for v in u.outputs if v.slot in state]
        events.append((reads,writes))
    saves,scratch=plan(events,stride)
    direct={}
    if os.getenv("LEAN_COPY_ALL","0")=="0":
        for i in list(saves):
            u=units[i]
            if u.kind not in ("column","increment"):continue
            old,new=u.inputs[-1],u.outputs[-1]
            check(state[old.slot]==saves[i][0] and state[new.slot]==stride+saves[i][0]
                  and old.shape==new.shape and old.dtype==new.dtype,"state pair")
            check(events[i][0]==events[i][1]==[saves[i]],"state use")
            direct[i]=u.kind
            del saves[i]
        scratch=max(size for off,size in saves.values())
    print("direct columns",list(direct.values()).count("column"),"counters",list(direct.values()).count("increment"))
    check((pitch+scratch)*WIDTH+2*stride+base<=MAX_BYTES,"memory cap")
    print("fields",len(links),"saves",len(saves),"bank",stride,"pitch",pitch,"scratch",scratch)
    kernels={}
    lines=[]
    for i,u in enumerate(units):
        ports=(u.inputs+(None,)*(4-len(u.inputs))+u.outputs if u.call>=0 else u.inputs+u.outputs)
        check(len(ports)<=8,"ports")
        def operand(v):
            if v is None:return 0,"SIZE_MAX",0,0
            s=v.slot
            if s in g.constants:
                check(table[s]+slots[s]["bytes"]<=mem["constant_bytes"],"weight extent")
                return 0,table[s],0,0
            if s in state:
                q=state[s]
                if q<stride:
                    staged=i in saves and saves[i][0]==q
                    return (3 if staged else 1),q,0,(scratch if staged else pitch)
                return 2,q-stride,pitch,pitch
            off=io if s in (logits.slot,token.slot) else stride+table[s]-base
            check(stride<=off and off+v.size<=(pitch if off==io else io),"activation extent")
            return 2,off,pitch,pitch
        roles,offsets,first,later=zip(*(operand(v) for v in ports+(None,)*(8-len(ports))))
        mask=sum(r<<(2*j) for j,r in enumerate(roles))
        pair=[]
        for step,pitches in enumerate((first,later)):
            if u.call>=0:
                op,args,y,_=g.calls[u.call]
                check(op==u.kind and op not in ("scaled_softmax","rms_scale") and
                      all((a.dtype,a.count)==(b.dtype,b.count) for a,b in zip(args,u.inputs,strict=True)),
                      "scalar shape")
                if op=="linear":
                    check(slots[args[1].slot]["storage"]=="bf16" and
                          pitches[0]==pitches[4]==pitch and roles[1]==0,"projection")
                    src,n=kernel(g,1,slots,u.call,pitches,{})
                    mark="constexpr uint tileRow=0;"
                    check(src.count(mark)==1 and n%32==0,"independent grid")
                    src=src.replace(mark,f"uint tileRow=gid/{n}u;gid%={n}u;")
                else:
                    src,n=kernel(g,1,slots,u.call,pitches,{})
                    if step and i in direct:
                        check(u.kind=="increment" and len(u.inputs)==1,"counter")
                        src=reuse_counter(src,n)
            else:
                check(all(slots[v.slot]["storage"]=="float32" for v in ports),"fused port")
                body,threads=u.shader
                if step and i in direct:
                    check(u.kind=="column","fused state")
                    body=reuse_column(body,u.inputs[-1].shape,threads,len(u.inputs)-1,len(ports)-1)
                src,n=spread((body,threads),pitches)
                check(n%WIDTH==0,"grid")
                n//=WIDTH
            check(0<n<2**32//WIDTH,"grid size")
            pair.append((kernels.setdefault(guard(src,n),len(kernels)),n))
        check(pair[0][1]==pair[1][1],"branch grid")
        off,size=saves.get(i,(0,0))
        save=kernels.setdefault(save_field(size,pitch,scratch),len(kernels)) if size else 0
        fields=[pair[0][0],pair[1][0],pair[0][1],mask,5 if u.call>=0 else 8,save,off,size//16]
        lines.append("{"+",".join(map(str,fields))+",{"+",".join(map(str,offsets))+"}}")
    check(len(lines)+len(saves)+WIDTH<=8192,"command cap")
    tape,select=selector()
    kernels[audit(pitch,stride)]=len(kernels)
    kernels[select]=len(kernels)
    source=["#include <metal_stdlib>\nusing namespace metal;",
            "inline void bad(device atomic_uint* e){atomic_store_explicit(e,1u,memory_order_relaxed);}",
            MATH,readers(True)+tape+"struct Result { Tape tape; float score; };\n"+
            "".join("inline float "+name+fn for name,fn in helpers.items())]
    source.extend(f"kernel void k{j}"+s for s,j in kernels.items())
    print("commands",len(lines),"archives",len(kernels))
    hashes=archive_kernels(root,source,name_prefix="lean",indirect=True)
    inc=root/"lean.inc"
    inc.write_text(f"constexpr size_t pitch={pitch},io={io},scratch={scratch},count={len(kernels)},saves={len(saves)};\n"
                   f"static_assert(stride=={stride} && scores.n=={logits.size});\n"
                   "constexpr Op code[]={\n"+",\n".join(lines)+"};\n")
    info={"archives":hashes,"source":digest(inc),"step":digest(root/"step.inc")}
    (root/"lean.json").write_text(json.dumps(info)+"\n")
    print("PASS single-bank feedback",info["source"],"step",info["step"])


if __name__=="__main__":
    main()
