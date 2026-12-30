"""E167. Measure the 8x8 FP32 matrix layout in the local strict SIMD archive."""
from pathlib import Path
import subprocess
import struct
import tempfile
from causal_pack import compile_one,save
from probes import DRIVER,check

SOURCE="""#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
kernel void probe(device const float *x [[buffer(0)]],device float *y [[buffer(1)]],
                  uint i [[thread_position_in_grid]]){
    if(i<32){
        simdgroup_float8x8 a;
        simdgroup_load(a,x,8);
        y[i]=a.thread_elements()[0]*64+a.thread_elements()[1];
    }
}
"""


def measure():
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        d=Path(tmp)
        save(d,"lanes",compile_one(SOURCE))
        raw=subprocess.check_output([DRIVER,"run",d/"lanes.metallib",d/"lanes.archive"],
                                    input=struct.pack("<1036f",*range(1036)),timeout=30)
    pairs=[divmod(int(i),64) for i in struct.unpack_from("<32f",raw)]
    print("FP32 8x8 lane elements",pairs)
    check(sorted(i for p in pairs for i in p)==list(range(64)),"lane coverage")
    masks=[m for m in (1,2,4,8,16) if all(p[0]//8==pairs[i^m][0]//8 for i,p in enumerate(pairs))]
    check(len(masks)==2 and all(b==a+1 for a,b in pairs),"layout")
    print("PASS rows share shuffle masks",masks)
    return pairs,masks


if __name__=="__main__":
    measure()
