"""Compile fresh prompt widths and link them with unchanged E382 feedback."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import torch

from dense_graph import archive_kernels
from emit import MATH
from ir import check
from readers import readers
from sequence_build import BASE,CONTROL,program,verify
from sequence_paths import image
from short_ir import lift,original,capture

WIDTHS=(2,4,8,16,32,64)


@torch.no_grad()
def main(explore=False,*,pair=False):
    torch.set_num_threads(4)
    g,links=capture(original())
    prior=image("chain")
    for f in ("graph.inc","resident.inc","schedule.inc","memory.json"):
        check((prior/f).read_bytes()==(CONTROL/f).read_bytes(),"deployment drift "+f)
    plan=json.loads((prior/"memory.json").read_text())
    helpers={}
    order,token,logits,state=lift(g,links,plan["slots"],helpers)
    root=Path(tempfile.mkdtemp(dir=BASE,prefix="short-")).resolve()
    kernels={}
    plans={}
    matrix_ids=set()
    keys=("narrow","spread") if explore else ("shared","tiled")
    for key in (("paired",) if pair else keys):
        builds=[]
        for n in WIDTHS:
            dense=n>=32 or (key!="shared" and n>=8)
            width=2 if n==2 else 8 if not dense and n>=8 else 4
            tile=n if dense and n<32 else None
            if key in ("narrow","paired") and n>=16:
                tile=8 if n==16 else 16
            print(key,"capacity",n,"shared rows",width,"tile",tile)
            builds.append(program(g,links,order,token,logits,n,dense,True,plan,kernels,
                                  True,True,regions=state,tile=tile,width=width,matrix_ids=matrix_ids,
                                  pair=pair and n in (8,16)))
        plans[key]=max(v for v,_ in builds),"".join(code for _,code in builds)
    verify(g,links)
    tape=Path(__file__).with_name("replay.hpp").read_text().split('R"MSL(',1)[1]
    layout=tape[tape.index("struct Tape"):tape.index("kernel void choose")]
    prefix=["#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;",
            "inline void bad(device atomic_uint* e){atomic_store_explicit(e,1u,memory_order_relaxed);}",
            MATH,readers(True)+layout+"".join("inline float "+name+fn for name,fn in helpers.items())]
    print("archiving",len(kernels),"kernels",root)
    hashes=archive_kernels(root,prefix+[f"kernel void k{idx}"+src for src,idx in kernels.items()],
                           name_prefix="seq",indirect=True)
    for key,(allocation,code) in plans.items():
        p=root/key
        p.mkdir()
        for src in (prior,root):
            for f in src.iterdir():
                if src==prior and f.name.startswith("seq"):
                    continue
                if f.suffix in (".archive",".metallib",".inc",".bin",".json"):
                    (p/f.name).symlink_to(f)
        header=(f"constexpr size_t allocation={allocation},kernelCount={len(kernels)};\n"+
                "#define AIOS_SEQUENCE_64 1\n#define AIOS_SEQUENCE_VARIABLE 1\n"+
                "#define AIOS_SEQUENCE_SHORT 1\n"+code)
        if key=="spread":
            check(matrix_ids,"expected matrix products")
            flags=",".join(str(int(i in matrix_ids)) for i in range(len(kernels)))
            header+="#define AIOS_SEQUENCE_SPREAD 1\nconstexpr bool matrixKernel[]={"+flags+"};\n"
            print("one SIMD group per threadgroup for",len(matrix_ids),"matrix kernels")
        (p/"sequence.inc").write_text(header)
        info=dict(source=sha256(header.encode()).hexdigest(),archives=hashes,widths=WIDTHS)
        (p/"sequence.json").write_text(json.dumps(info,indent=2)+"\n")
        print("image",key,info["source"],"feedback",sha256((p/"step.inc").read_bytes()).hexdigest())
    (BASE/("paired-image" if pair else "short-wide" if explore else "short-image")).write_text(str(root)+"\n")
    print("PASS short prompt compilation, original checkpoint and E382 feedback links")


if __name__=="__main__":
    main()
