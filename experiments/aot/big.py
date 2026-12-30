"""Compile the five publisher shards into aligned BF16 segments for M3 Max."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct

from graph import BIG,graph,require,schema,unique
from lower import lower,header

SRC=Path("models/qwen3-8b")
OUT=Path("build/aot/8b")
LOCK=json.loads(Path(__file__).with_name("8b.json").read_text())
FILES=LOCK["files"]


def inspect():
    for name,row in FILES.items():
        with (SRC/name).open("rb") as f:
            require((SRC/name).stat().st_size==row["size"] and
                    hashlib.file_digest(f,"sha256").hexdigest()==row["sha256"],"hash "+name)
    cfg=json.loads((SRC/"config.json").read_bytes(),object_pairs_hook=unique)
    require({k:cfg[k] for k in BIG}==BIG,"architecture")
    index=json.loads((SRC/"model.safetensors.index.json").read_bytes(),object_pairs_hook=unique)
    specs=schema(cfg)
    mapped=index["weight_map"]
    require(set(mapped)==set(specs),"tensor set")
    ranges={}
    for name in sorted(set(mapped.values())):
        require(name in FILES,"untrusted shard")
        with (SRC/name).open("rb") as f:
            length,=struct.unpack("<Q",f.read(8))
            require(0<length<=1048576,"header size")
            tensors=json.loads(f.read(length),object_pairs_hook=unique)
        tensors.pop("__metadata__",None)
        require(set(tensors)=={k for k,v in mapped.items() if v==name},"index mismatch")
        end=0
        for k,row in sorted(tensors.items(),key=lambda item:item[1]["data_offsets"][0]):
            a,b=row["data_offsets"]
            require(row["dtype"]=="BF16" and row["shape"]==specs[k] and a==end and
                    b-a==2*math.prod(specs[k]),"layout "+k)
            ranges[k]=(name,8+length+a,b-a)
            end=b
        require(end+8+length==FILES[name]["size"],"payload")
    require(sum(r[2] for r in ranges.values())==index["metadata"]["total_size"],"size")
    return cfg,ranges


def main():
    cfg,ranges=inspect()
    print("original",LOCK["revision"],"checked",len(ranges),"tensor spans",flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    # Keep each layer in one contiguous region, including all fused projections.
    segments=[]
    tensors={}
    offset=0
    def emit(keys):
        nonlocal offset
        start=offset
        name=f"part-{len(segments):02}.bf16"
        temp=OUT/(name+".tmp")
        digest=hashlib.sha256()
        with temp.open("wb") as f:
            for k in keys:
                shard,pos,length=ranges[k]
                tensors[k]=dict(shape=specs[k],offset=offset,bytes=length,bits=16)
                require(offset%256==0,"alignment")
                with (SRC/shard).open("rb") as src:
                    src.seek(pos)
                    while length:
                        buf=src.read(min(8<<20,length))
                        require(buf,"truncated source")
                        f.write(buf)
                        digest.update(buf)
                        length-=len(buf)
                        offset+=len(buf)
        temp.replace(OUT/name)
        segments.append((name,start,offset-start,digest.hexdigest()))

    specs=schema(cfg)
    emit(["model.embed_tokens.weight"])
    for i in range(cfg["num_hidden_layers"]):
        emit([k for k in specs if k.startswith(f"model.layers.{i}.")])
    emit(["model.norm.weight","lm_head.weight"])
    g=graph(cfg,tensors,(LOCK["revision"],FILES["config.json"]["sha256"]))
    plan=lower(g)
    for cmd in plan["commands"]:
        for a in cmd["args"]:
            if a[0]=="weights":
                require(any(b<=a[1]<b+n for _,b,n,_ in segments),"segment")
    for name,data in [("graph",g),("plan",plan)]:
        (OUT/(name+".json")).write_text(json.dumps(data,indent=2)+"\n")
    (OUT/"schedule.hpp").write_text(header(plan))
    h=["#pragma once","#define AIOS_QWEN_8B 1","namespace compiled {",
       "inline constexpr unsigned bits=16;",
       f'inline constexpr char tokens[]="{FILES["tokenizer.json"]["sha256"]}";',
       f"inline constexpr size_t bytes={offset}ull,embedStride=8192,layers={segments[1][1]},stride={segments[1][2]};"]
    for key,field in zip([k for k in specs if k.startswith("model.layers.0.")],
                         ["input","qkv",None,None,"qnorm","knorm","out","post","gate_up",None,"down"],strict=True):
        if field:
            h.append(f"inline constexpr size_t {field}={tensors[key]['offset']-segments[1][1]};")
    h+=["struct Segment { const char* name; size_t base,length; const char* sha; };",
        "inline constexpr Segment segments[]={"]
    h+=['{"%s",%dull,%dull,"%s"},'%s for s in segments]
    h+=["};","}"]
    (OUT/"layout.h").write_text("\n".join(h)+"\n")
    for name in ("tokenizer.json","LICENSE"):
        shutil.copyfile(SRC/name,OUT/name)
    print("compiled 8B",len(segments),"segments",offset,"bytes",len(plan["commands"]),
          "ops scratch",plan["memory"]["bytes"],"KV",plan["cache"]["bytes"])


if __name__=="__main__":
    main()
