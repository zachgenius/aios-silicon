"""Generate a serial GPU schedule from the existing graph, retaining E141 matrix code."""
from pathlib import Path
import subprocess
import tempfile
from backend import HERE,compile_graph,check,matrix
from probes import slices,DRIVER
from emit import MATH
from ir import TYPES

PREAMBLE="""#include <metal_stdlib>
using namespace metal;
inline void bad(device atomic_uint *e){atomic_store_explicit(e,1u,memory_order_relaxed);}
"""+MATH
EXACT={"embedding","add","select","transpose"}
FULL=EXACT|{"gelu","layer_norm","softmax","tanh","div"}


def shader(call):
    op,args,y,body=call
    if op in ("linear","matmul"):
        if len(args)==2:
            return None
        # The last reduction stage writes directly to the output slot.
        return PREAMBLE+f"""kernel void probe(device const float* b [[buffer(2)]],
device float* o [[buffer(4)]],uint i [[thread_position_in_grid]]){{
    o[i]+=b[i%{y.shape[-1]}];
}}"""
    check(op in FULL,"unsupported scalar op "+op)
    params=[f"device {TYPES[v.dtype]}* {'abcdo'[j]} [[buffer({j})]]"
            for j,v in [*enumerate(args),(4,y)]]
    params+=["device atomic_uint* err [[buffer(5)]]","uint i [[thread_position_in_grid]]"]
    return PREAMBLE+"kernel void probe("+",".join(params)+"){"+body+"}"


def archive(root,num,source):
    name=f"aux{num}"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        code=Path(tmp)/"input.metal"
        code.write_text(source)
        path=root/(name+".archive")
        subprocess.run([DRIVER,"build",code,path],check=True,timeout=30)
        raw=path.read_bytes()
        pos,n=slices(raw)[0x1000017,13]
        (root/(name+".metallib")).write_bytes(raw[pos:pos+n])


def compile_resident(g):
    control,count=compile_graph(g,direct=True)
    root=control.parent
    registry={}
    plan=[]
    for call in g.calls:
        op=call[0]
        product=matrix(call)
        src=shader(call)
        index=0
        if src:
            if src not in registry:
                registry[src]=len(registry)+1
                archive(root,registry[src],src)
            index=registry[src]
        # Minimum GPU coverage (1 matrix, 2 exact scalar, 3 all scalar).
        level=1 if product else 2 if op in EXACT else 3
        plan.append((level,index))
    check(len(plan)<=8192 and len(registry)<=256,"schedule limit")
    # Keep exact scalar work on CPU unless it connects two matrix calls.
    # An isolated run would create a new wait without removing one.
    previous=None
    for j,(level,index) in enumerate(plan):
        if level==1:
            if previous is not None:
                for k in range(previous+1,j):
                    plan[k]=(2,plan[k][1])
            previous=j
        else:
            if level==3:
                previous=None
            plan[j]=(3,index)
    rows=",".join(f"{{{level},{index}}}" for level,index in plan)
    (root/"resident.inc").write_text(f"constexpr unsigned auxCount={len(registry)};\n"
                                     +"constexpr Step steps[]={"+rows+"};\n")
    exe=root/"resident"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc","-Wl,-dead_strip",
                    "-framework","Metal","-framework","Foundation","-iquote",root,
                    HERE/"resident.mm","-o",exe],check=True)
    binary=exe.read_bytes()
    check(b"kernel void " not in binary and b"newLibraryWithSource:" not in binary,"runtime MSL")
    libs=subprocess.check_output(["otool","-L",exe],text=True).lower()
    check(not any(t in libs for t in ("libtorch","libpython","onnxruntime","coreml","mlx.","accelerate.framework")),
          "runtime dependency")
    waits={"R":count}
    for i,key in enumerate("MEF",1):
        flags=[level<=i for level,_ in plan]
        waits[key]=sum(curr and not prev for prev,curr in zip([False]+flags,flags))
    print("PASS standalone host, strict archives",len(registry),"auxiliary pipelines, expected waits",waits)
    return exe,control,waits
