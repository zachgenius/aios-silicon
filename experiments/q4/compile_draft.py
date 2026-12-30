"""Bind the pinned local BF16 DFlash2 checkpoint without importing an ML runtime."""
from pathlib import Path
from hashlib import file_digest, sha256
import os
import json
import struct
from math import prod
from compile import ROOT, require, stamp

CONFIG="62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"
SHA="9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1"


def shapes():
    expected={"fc.weight":[2048,10240],"hidden_norm.weight":[2048],"norm.weight":[2048],
              "candidate_selector.hidden_projection.weight":[256,2048]}
    for side in ("predecessor","successor"):
        expected[f"candidate_selector.{side}_codebook"]=[248320,256]
    for i in range(5):
        layer=f"layers.{i}."
        for sub in ("attention","mlp"):
            expected[layer+sub+"_conv.base_kernel"]=[2,2,2048]
            expected[layer+sub+"_conv.kernel_projection.weight"]=[512,2048]
        for norm in ("input","post_attention"):
            expected[layer+norm+"_layernorm.weight"]=[2048]
        for op in ("q","k","v","o"):
            expected[layer+"self_attn."+op+"_proj.weight"]=[2048 if op in "qo" else 256,2048]
        for op in ("q","k"):
            expected[layer+"self_attn."+op+"_norm.weight"]=[128]
        for op in ("gate","up","down"):
            expected[layer+"mlp."+op+"_proj.weight"]=[2048,6144] if op=="down" else [6144,2048]
    return expected


def compile_draft(folder):
    raw=(folder/"config.json").read_bytes()
    require(sha256(raw).hexdigest()==CONFIG,"draft config changed")
    config=json.loads(raw)
    with (folder/"model.safetensors").open("rb") as f:
        st=stamp(f)
        require(file_digest(f,"sha256").hexdigest()==SHA,"draft checksum")
        f.seek(0)
        n=struct.unpack("<Q",f.read(8))[0]
        require(0<n<1048576,"header")
        tensors=json.loads(f.read(n))
        spec=shapes()
        require(tensors.keys()==spec.keys(),"tensor set")
        lines=["constexpr unsigned long long draftStamp[]={"+",".join(str(x)+"ull" for x in st)+"};",
               "const std::map<std::string,Tensor> draftTensors={"]
        end=0
        for name,t in sorted(tensors.items(),key=lambda kv:kv[1]["data_offsets"][0]):
            shape=spec[name]
            a,b=t["data_offsets"]
            require(t["shape"]==shape and t["dtype"]=="BF16" and a==end and
                    b-a==2*prod(shape) and (n+8+a)%4==0,name)
            dims=(shape[::-1]+[1,1])[:3]
            lines.append('{"%s",{%d,%d,%d,30,%dull,%dull}},'%(name,*dims,n+8+a,b-a))
            end=b
        require(end+n+8==st[0] and stamp(f)==st,"draft length or metadata")
        lines.append("};")
        dest=ROOT/"draft_layout.hpp"
        contents="\n".join(lines)+"\n"
        if not dest.exists() or dest.read_text()!=contents:
            dest.write_text(contents)
        print("BF16",len(spec),"tensors",end//2,"parameters",SHA,config["dflash_config"])


if __name__=="__main__":
    compile_draft(Path(os.environ["Q4_DRAFT"]))
