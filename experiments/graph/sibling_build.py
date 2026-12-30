"""E399. Compile a feedback graph at one depth across independent siblings."""
from pathlib import Path
import json
import torch

from dense_graph import archive_kernels
from emit import MATH
from ir import check,MAX_BYTES
from memory import padded
from readers import readers
from resident_build import bindings
from sequence_paths import image
from step_build import layout,program
from step_chain import chains
from step_plan import capture,original
from tile_build import kernel
from phase_build import digest

WIDTH=8


def spread(shader,pitches):
    # Existing fused shaders use float pointers. Keep entire SIMD groups
    # within a branch when i is reset at each row boundary.
    source,n=shader
    arg="uint i [[thread_position_in_grid]]){"
    check(source.count(arg)==1 and ("simd_" not in source or n%32==0),"fused grid")
    shift="".join(f"p{j}+=sibling*{p//4}u;" for j,p in enumerate(pitches) if p)
    check(all(p%4==0 for p in pitches),"float alignment")
    body=f"uint sibling=i/{n}u;i%={n}u;"+shift
    return source.replace(arg,arg+body+"{")+"}",WIDTH*n


@torch.no_grad()
def main(depth=None,*,inspect_depth=False):
    torch.set_num_threads(4)
    root=image("narrow")
    plan=json.loads((root/"memory.json").read_text())
    slots=plan["slots"]
    g,links=capture(original())
    helpers={}
    (_,units,token,logits),=chains(g,links,slots,helpers)
    scalar={}
    high,code=program(g,links,units,token,logits,plan,scalar)
    header=f"constexpr size_t allocation={high},kernelCount={len(scalar)};\n"+code
    check(header==(root/"step.inc").read_text(),"E398 feedback drift")
    state,table,end=layout(g,links,units,token,logits,plan)
    stride,*_=bindings(g,links,1)
    base=plan["arena_bytes"]
    # A row owns the new state, compact live temporaries and a final
    # score vector. The input ID dies before the last score write.
    state_bytes=(2 if depth else 1)*stride
    io=state_bytes+end-base
    pitch=io+padded(logits.size)
    check(pitch*WIDTH+2*stride+base<=MAX_BYTES and pitch%256==0,"workspace cap")
    check(token.size==8 and max(i for i,u in enumerate(units) if token in u.inputs)
          <len(units)-1 and units[-1].outputs==(logits,),"token and score alias")

    def operand(v):
        if v is None:return 0,"SIZE_MAX",0
        s=v.slot
        if s in g.constants:
            check(table[s]+slots[s]["bytes"]<=plan["constant_bytes"],"weight extent")
            return 0,table[s],0
        if s in state:
            q=state[s]
            check(q%stride+v.size<=stride,"state bound")
            if q<stride:return 1,q,pitch if depth else 0
            return 2,q-stride,pitch
        off=io if s in (logits.slot,token.slot) else state_bytes+table[s]-base
        check(state_bytes<=off and off+v.size<=(pitch if off==io else io),"activation bound")
        return (3 if depth else 2),off,pitch

    kernels={}
    lines=[]
    projections={}
    matrices=volume=0
    for u in units:
        check(all(v.slot not in state or state[v.slot]>=stride for v in u.outputs),"read bank write")
        ports=(u.inputs+(None,)*(4-len(u.inputs))+u.outputs if u.call>=0 else u.inputs+u.outputs)
        check(len(ports)<=8,"ports")
        roles,offsets,pitches=zip(*(operand(v) for v in ports+(None,)*(8-len(ports))))
        mask=sum(r<<(2*i) for i,r in enumerate(roles))
        if u.call>=0:
            op,args,y,_=g.calls[u.call]
            check(op==u.kind and op not in ("scaled_softmax","rms_scale") and
                  len(args)==len(u.inputs) and all((a.dtype,a.count)==(b.dtype,b.count)
                  for a,b in zip(args,u.inputs)),"scalar shape")
            shared=kernel(g,WIDTH,slots,u.call,pitches,{})
            separate=shared
            if op=="linear":
                check(slots[args[1].slot]["storage"]=="bf16" and
                      pitches[0]==pitches[4]==pitch and roles[1]==0,"projection")
                if inspect_depth:
                    rows,k=args[1].shape
                    check(len(args)==2 and y.count==rows and args[0].count==k and
                          slots[args[1].slot]["bytes"]==2*rows*k,"dense extent")
                    projections[len(lines)]=(rows,k)
                matrices+=1
                volume+=slots[args[1].slot]["bytes"]
                src,n=kernel(g,1,slots,u.call,pitches,{})
                mark="constexpr uint tileRow=0;"
                check(src.count(mark)==1 and n%32==0,"independent grid")
                separate=src.replace(mark,f"uint tileRow=gid/{n}u;gid%={n}u;"),WIDTH*n
        else:
            check(all(slots[v.slot]["storage"]=="float32" for v in ports),"fused port")
            separate=shared=spread(u.shader,pitches)
        records=[]
        for src,n in ((separate,) if depth else (shared,separate)):
            if depth:
                check(n%WIDTH==0,"row grid")
                n//=WIDTH
                src=depth[0](src,n)
            check(0<n<2**32,"grid size")
            records.extend([kernels.setdefault(src,len(kernels)),n])
        fields=records+[mask,5 if u.call>=0 else 8]
        lines.append("{"+",".join(map(str,fields))+",{"+",".join(map(str,offsets))+"}}")
    check(0<matrices and len(lines)+WIDTH<=8192,"schedule cap")
    print("commands",len(lines),"projections",matrices,"logical BF16 bytes",volume*WIDTH,"to",
          volume*WIDTH if depth else volume)
    print("state",stride,"scratch",io-state_bytes,"IO",pitch-io,"per branch",pitch,"private total",pitch*WIDTH)
    source=["#include <metal_stdlib>\nusing namespace metal;",
            "inline void bad(device atomic_uint* e){atomic_store_explicit(e,1u,memory_order_relaxed);}",
            MATH,readers(True)+"".join("inline float "+name+fn for name,fn in helpers.items())]
    label="depth" if depth else "sibling"
    if depth:
        tape,select=depth[1]()
        source[3]+=tape
        kernels[select]=len(kernels)
    source.extend(f"kernel void k{j}"+s for s,j in kernels.items())
    inc=root/(label+".inc")
    header=(f"constexpr size_t width={WIDTH},pitch={pitch},io={io},count={len(kernels)};\n"
                   f"static_assert(stride=={stride} && scores.n=={logits.size});\n"
                   "constexpr Op code[]={\n"+",\n".join(lines)+"};\n")
    if inspect_depth:
        check(depth and header==inc.read_text(),"E400 layout changed")
        return root,pitch,projections
    print("compiling",len(kernels),"shader archives")
    hashes=archive_kernels(root,source,name_prefix=label,indirect=True)
    inc.write_text(header)
    info={"archives":hashes,"source":digest(inc),"step":digest(root/"step.inc")}
    (root/(label+".json")).write_text(json.dumps(info)+"\n")
    print("PASS",label,"lowering",info["source"],"step",info["step"])


if __name__=="__main__":
    main()
