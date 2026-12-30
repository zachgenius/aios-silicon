"""Link fresh feedback commands against the original scalar and E375 prompt images."""
from hashlib import sha256
from pathlib import Path
import json
import tempfile

import torch
from dense_graph import archive_kernels
from emit import MATH
from ir import check,MAX_BYTES
from memory import padded,place
from readers import readers
from resident_build import bindings
from sequence_build import verify
from sequence_paths import image
from step_plan import programs,capture,original
from tile_build import BASE,CONTROL


def layout(g,links,units,token,logits,plan):
    # The prompt scratch is dead before the first feedback command. Reserve
    # it again from zero and check every inclusive interval independently.
    stride,_,_,loc=bindings(g,links,1)
    state={}
    for j,(_,args,y,_) in enumerate(g.calls):
        for k,x in [*enumerate(args),(4,y)]:
            v=loc[j][k]
            if v>=0:
                check(state.setdefault(x.slot,v)==v and v+x.size<=2*stride,"state location")
    check(len(state)==len(links)*2,"state fields")
    slots=plan["slots"]
    external=set(state)|set(g.constants)|{token.slot,logits.slot}
    spans={}
    for j,u in enumerate(units):
        for v in u.inputs:
            if v.slot not in external:
                spans[v.slot]=(spans[v.slot][0],j)
        for v in u.outputs:
            if v.slot not in external:
                spans[v.slot]=(j,j)
    check(units[-1].outputs==(logits,) and token not in units[-1].inputs,"score lifetime")
    sizes={s:padded(g.values[s].size) for s in spans}
    used,offsets=place(spans,sizes,sorted(spans,key=lambda s:(-sizes[s],s)))
    active=[]
    for s,(lo,hi) in sorted(spans.items(),key=lambda item:item[1]):
        active=[x for x in active if spans[x][1]>=lo]
        off=offsets[s]
        check(off%256==0 and 0<=off<=used-sizes[s] and all(
            offsets[x]+sizes[x]<=off or off+sizes[s]<=offsets[x] for x in active),"alias")
        active.append(s)
    base=plan["arena_bytes"]
    check(base+used<=MAX_BYTES,"data budget")
    table={s:slots[s]["offset"] for s in external-set(state)}
    table.update({s:base+v for s,v in offsets.items()})
    table.update(state)
    print("feedback scratch bytes",used,"stride",stride,"state fields",len(links))
    return state,table,base+used


def program(g,links,units,token,logits,plan,kernels):
    state,address,high=layout(g,links,units,token,logits,plan)
    lines=[]
    for u in units:
        if u.call>=0:
            shader=-1-u.call
            threads=0
            ports=(*u.inputs,*([None]*(4-len(u.inputs))),*u.outputs)
        else:
            source,threads=u.shader
            shader=kernels.setdefault(source,len(kernels))
            ports=u.inputs+u.outputs
            check(all(plan["slots"][v.slot]["storage"]=="float32" for v in ports),"shader storage")
        check(len(ports)<=8,"ports")
        mask=sum(1<<j for j,v in enumerate(ports) if v and v.slot in state)
        fields=",".join(str(address[v.slot]) if v else "SIZE_MAX" for v in
                        (*ports,*([None]*(8-len(ports)))))
        lines.append(f"{{{shader},{threads},{mask},{{{fields}}}}}")
    check(len(lines)+2<=8192,"program cap")
    return high,"constexpr sequence::Command code[]={\n"+",\n".join(lines)+"};\n"


@torch.no_grad()
def main(lower=None,pointer="step-image"):
    torch.set_num_threads(4)
    g,links=capture(original())
    prior=image("parallel")
    for f in ("graph.inc","resident.inc","schedule.inc","memory.json"):
        check((prior/f).read_bytes()==(CONTROL/f).read_bytes(),"image drift "+f)
    plan=json.loads((prior/"memory.json").read_text())
    roots=Path(tempfile.mkdtemp(dir=BASE,prefix="step-")).resolve()
    kernels={}
    plans={}
    helpers={}
    args=(g,links,plan["slots"])
    variants=lower(*args,helpers) if lower else programs(*args)
    for key,units,token,logits in variants:
        print(key,"commands",len(units)+2,"projections",sum(u.kind=="linear" for u in units))
        plans[key]=program(g,links,units,token,logits,plan,kernels)
    check(bool(plans),"missing programs")
    verify(g,links)
    source=["#include <metal_stdlib>\nusing namespace metal;",
            "inline void bad(device atomic_uint* e){atomic_store_explicit(e,1u,memory_order_relaxed);}",
            MATH,readers(True)+"".join("inline float "+name+fn for name,fn in helpers.items())]
    source+=[f"kernel void k{j}"+s for s,j in kernels.items()]
    print("feedback archives",len(kernels),roots)
    hashes=archive_kernels(roots,source,name_prefix="step",indirect=True)
    for key,(high,code) in plans.items():
        p=roots/key
        p.mkdir()
        for src in (prior,roots):
            for f in src.iterdir():
                if f.suffix in (".archive",".metallib",".inc",".bin",".json"):
                    (p/f.name).symlink_to(f)
        header=f"constexpr size_t allocation={high},kernelCount={len(kernels)};\n"+code
        (p/"step.inc").write_text(header)
        info=dict(source=sha256(header.encode()).hexdigest(),archives=hashes)
        (p/"step.json").write_text(json.dumps(info,indent=2)+"\n")
        print("step image",key,info["source"])
    (BASE/pointer).write_text(str(roots)+"\n")
    print("PASS feedback compilation and original scalar verification")


if __name__=="__main__":
    main()
