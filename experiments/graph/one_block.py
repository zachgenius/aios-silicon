"""E409. Try different contiguous K runs within each eight-channel panel."""
from pathlib import Path
import os
import json
import sys
import subprocess

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_build import compile_one,save,inventory,ROOT,check,digest
from one_metal import PRELUDE
from branch_matrix_plan import shader
from branch_matrix_probe import probe

BLOCKS=(8,32,128)


def tiled(src,k,block):
    old=f"src+(col+8*c)*{k}u+j,{k}u,ulong2(0),true"
    if src.count(old)!=1 or block not in BLOCKS:
        raise ValueError("matrix load")
    return src.replace(old,f"src+(col+8*c)*{k}u+(j/{block})*{8*block}+j%{block},{block},ulong2(0),true")


def wide(m,k,pitch,block):
    body,_=shader(m,k,pitch)
    old="w+col*inner+j,inner,ulong2(0),true"
    check(body.count(old)==1 and block in BLOCKS,"wide load")
    return PRELUDE+"kernel void probe"+body.replace(old,
        f"w+col*inner+(j/{block})*{8*block}+j%{block},{block},ulong2(0),true")


def narrow(m,k,width,block,pitch=0):
    check(k%128==0 and m%8==0 and block in BLOCKS and width in (1,2,4),"shape")
    mask="device const uint* done [[buffer(9)]]," if pitch else ""
    live="if(!done[r])" if pitch else ""
    group="uint q=gid/32;" if pitch else f"""
    uint group=gid/32,panel=group/{m}u,q=group%{m}u;
    a+=panel*{width*k}u;
    o+=panel*{width*m}u;"""
    return PRELUDE+f"""
kernel void probe(device const float* a [[buffer(0)]],device const ushort* raw [[buffer(1)]],
    device float* o [[buffer(4)]],{mask}uint gid [[thread_position_in_grid]]){{
    {group}
    constexpr uint block={block//4};
    uint lane=gid%32;
    auto w=(device const ushort4*)(raw+(q/8)*{8*k}u+(q%8)*{block}u);
    float4 z[{width}];
    for(uint r=0;r<{width};r++)z[r]=0;
    for(uint j=lane;j<{k//4};j+=32){{
        float4 v=as_type<float4>(uint4(w[(j/block)*(8*block)+j%block])<<16);
        for(uint r=0;r<{width};r++){live}{{
            float4 x=((device const float4*)(a+r*{pitch//4 or k}u))[j];
            z[r]=fma(x,v,z[r]);
        }}
    }}
    for(uint r=0;r<{width};r++){live}{{
        float y=simd_sum((z[r].x+z[r].y)+(z[r].z+z[r].w));
        if(!lane)o[r*{pitch//4 or m}u+q]=y;
    }}
}}
"""


def main():
    pitch,items,_=inventory()
    pins=json.loads((ROOT/"panel_probe.json").read_text())
    check(all(digest(ROOT/p)==h for p,h in pins.items()),"panel drift")
    for j in (0,1,2):
        m,k=next((m,k) for m,k,_,unit in items if unit==j)
        check(all(q==k for _,q,_,unit in items if unit==j),"kernel geometry")
        for block in BLOCKS:
            for b,src in ((4,narrow(m,k,4,block,pitch)),(8,wide(m,k,pitch,block))):
                save(ROOT,f"run{b}_{block}_{j}",compile_one(src,indirect=True))
    exe=ROOT/"block_probe"
    subprocess.run(["xcrun","clang++","-std=c++20","-O3","-fobjc-arc","-framework","Metal",
                    "-framework","Foundation","-iquote",ROOT,"-DAIOS_BLOCK_PROBE",
                    Path(__file__).with_name("panel_probe.mm"),"-o",exe],check=True,timeout=90)
    print("probe",digest(exe))
    check_only=os.environ["VM_STAGE"]=="one_block_check"
    if not check_only and not probe():
        print("DEFERRED unstable E400 control")
        return
    for b in (4,8):
        subprocess.run([exe,ROOT,str(b),*(["verify"] if check_only else [])],check=True,timeout=90)


if __name__=="__main__":
    main()
