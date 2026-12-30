"""E408. Replay the compiled internal projection shapes independently of the model."""
from pathlib import Path
import json
import os
import re
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_matrix_plan import shader
from pick_meter_link import verify,ROOT,digest,check
from branch_matrix_probe import probe

MODES=("branch_mm","panel","duo")


def variant(rows,k,pitch,mode):
    src,n=shader(rows,k,pitch)
    if mode=="branch_mm":
        return src,n
    check(mode in MODES and rows%16==0 and rows<8192,"panel geometry")
    old="simdgroup_load(weight,w+col*inner+j,inner,ulong2(0),true);"
    check(src.count(old)==1,"matrix source")
    src=src.replace(old,"simdgroup_load(weight,w+col*inner+j*8,8);")
    if mode=="panel":
        return src,n
    # Compute two independent eight-column output panels per SIMD group.
    # Both accumulators preserve the original K iteration and reduction tree.
    src=src.replace("col=gid/(32*parts)*8","col=gid/(32*parts)*16")
    src=src.replace("for(uint j=","auto second=acc; for(uint j=")
    mac="simdgroup_multiply_accumulate(acc,x,weight,acc);"
    src=src.replace(mac,mac+"""
            simdgroup_load(weight,w+(col+8)*inner+j*8,8);
            simdgroup_multiply_accumulate(second,x,weight,second);""")
    src=src.replace("float2 pair=float2(acc.thread_elements()[0],acc.thread_elements()[1]);",
                    """float4 pair=float4(acc.thread_elements()[0],acc.thread_elements()[1],
                            second.thread_elements()[0],second.thread_elements()[1]);""")
    src=src.replace("threadgroup float2 partial","threadgroup float4 partial")
    src=src.replace("col+offset)=pair;","""col+offset)=pair.xy;
        if(live)*(device float2*)(o+row*pitch+col+8+offset)=pair.zw;""")
    return src,n//2


def table():
    mem=json.loads((ROOT/"memory.json").read_text())
    lengths={v["offset"]:v["bytes"] for v in mem["slots"] if v.get("storage")=="bf16"}
    text=(ROOT/"depth.inc").read_text()
    pitch=int(re.search(r"pitch=(\d+),",text)[1])
    lines=text.splitlines()[3:]
    patches=re.findall(r"\{(\d+),\d+,\d+,(\d+),(\d+)\}",(ROOT/"branch_mm.inc").read_text())
    ops=[]
    for index,unit,threads in patches[:-1]:
        m=re.match(r"\{\d+,(\d+),771,5,\{\d+,(\d+),",lines[int(index)])
        check(m,"projection")
        t,off=map(int,m.groups())
        rows=t//32
        k=lengths[off]//(2*rows)
        check(k<=3584 and t==rows*32 and lengths[off]==2*k*rows and off+lengths[off]<=mem["constant_bytes"]
              and int(threads)==rows*16,"extent")
        ops.append((rows,k,off,int(unit)))
    check(len(ops)==186 and int(patches[-1][0])==len(lines)-1,"projection count")
    return pitch,ops


def build():
    sys.path.append(str(Path(__file__).resolve().parents[1]/"isa"))
    from causal_pack import compile_one,save
    pitch,ops=table()
    mm=json.loads((ROOT/"branch_mm.json").read_text())
    kernels={}
    for rows,k,_,j in ops:
        check(digest(ROOT/f"branch_mm{j}.archive")==mm["archives"][j],"control archive")
        if j in kernels:
            check(kernels[j]==k,"inner")
            continue
        kernels[j]=k
        for mode in MODES[1:]:
            body,_=variant(rows,k,pitch,mode)
            src="#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\nkernel void probe"+body
            save(ROOT,mode+str(j),compile_one(src,indirect=True))
    check(sorted(kernels)==[0,1,2],"matrix archives")
    header=ROOT/"panel_ops.inc"
    header.write_text("constexpr size_t pitch="+str(pitch)+";\nconstexpr Op ops[]={\n"+
                      ",\n".join("{"+",".join(map(str,op))+"}" for op in ops)+"};\n")
    exe=ROOT/"panel_probe"
    subprocess.run(["xcrun","clang++","-std=c++20","-O3","-fobjc-arc","-framework","Metal",
                    "-framework","Foundation","-iquote",ROOT,Path(__file__).with_suffix(".mm"),
                    "-o",exe],check=True,timeout=90)
    paths=[header,exe,ROOT/"data.bin"]+[ROOT/f"{m}{j}.archive" for m in MODES for j in kernels]
    pins={p.name:digest(p) for p in paths}
    check(pins["data.bin"]==json.loads((ROOT/"manifest.json").read_text())["weights_sha256"],"weights")
    (ROOT/"panel_probe.json").write_text(json.dumps(pins,sort_keys=True)+"\n")
    print("pins",pins)
    print("PASS panel probe build",digest(ROOT/"panel_probe.json"))


if __name__=="__main__":
    verify()
    if os.environ["VM_STAGE"]=="panel_build":
        build()
    else:
        stamp=ROOT/"panel_probe.json"
        check(all(digest(ROOT/f)==h for f,h in json.loads(stamp.read_text()).items()),"probe drift")
        print("proof",digest(stamp))
        if probe():
            subprocess.run([ROOT/"panel_probe",ROOT,os.getenv("BRANCH_REVERSE","0")],check=True,timeout=100)
        else:
            print("DEFERRED unstable E400 control")
