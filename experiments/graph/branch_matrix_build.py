"""E404. Specialize only the verified E400 linear operations. Keep the checkpoint layout."""
from collections import Counter
import json

from depth_build import guard,selector
from sibling_build import main as inspect
from dense_graph import archive_kernels
from phase_build import digest
from tile_build import shared_projection
from readers import readers
from ir import check
from branch_matrix_plan import shader,lane
from attention_lanes import measure


def shared(b,rows,k,pitch):
    body=shared_projection(b,k,rows,pitch,pitch,masked=True)
    return """(device const float* a [[buffer(0)]],device const ushort* p [[buffer(1)]],
        device float* o [[buffer(4)]],device atomic_uint* err [[buffer(5)]],
        device const uint* done [[buffer(9)]],uint gid [[thread_position_in_grid]]){
        BFRead b{p};
    """+body+"}",rows*32


def build(root,pitch,ops,label):
    kernels={}
    patches=[]
    for i,(rows,k) in ops.items():
        fields=[i]
        for b in (4,8):
            src,n=shader(rows,k,pitch) if label=="branch_mm" else shared(b,rows,k,pitch)
            fields.extend((kernels.setdefault(src,len(kernels)),n))
        patches.append("{"+",".join(map(str,fields))+"}")
    parts=["#include <metal_stdlib>","#include <metal_simdgroup_matrix>",
           "using namespace metal;",readers(True)]
    parts.extend(f"kernel void k{j}"+s for s,j in kernels.items())
    hashes=archive_kernels(root,parts,name_prefix=label,indirect=True)
    inc=root/(label+".inc")
    inc.write_text(f'constexpr const char* family="{label}";\n'
                   f'constexpr size_t alternatives={len(kernels)};\n'
                   'constexpr Patch patches[]={\n'+",\n".join(patches)+"};\n")
    meta=dict(source=digest(inc),base=digest(root/"depth.json"),archives=hashes)
    (root/(label+".json")).write_text(json.dumps(meta)+"\n")
    print(label,"kernels",len(kernels),"patches",len(patches),"schedule",meta["source"])


if __name__=="__main__":
    pairs,_=measure()
    for i,pair in enumerate(pairs):
        row,col=lane(i)
        check(pair==(8*row+col,8*row+col+1),"SIMD lane ownership")
    root,pitch,ops=inspect((guard,selector),inspect_depth=True)
    size=sum(2*r*k for r,k in ops.values())
    print("projections",dict(Counter(ops.values())))
    for b in (4,8):
        print("width",b,"logical BF16 operand bytes per level",b*size,"shared or matrix",size)
    for label in ("branch_mm","branch_reg"):
        build(root,pitch,ops,label)
    print("PASS compiled branch-axis matrix and masked register control")
