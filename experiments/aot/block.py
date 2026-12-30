"""Check the pinned Qwen4 header map and compile only the first original block."""
import array
import hashlib
import json
import math
import shutil
import struct
import sys
from pathlib import Path
from get_block import ROOT, REV, PREFIX
from graph import unique,require

OUT=Path("build/aot/block")
LOCK=json.loads(Path(__file__).with_name("q4.json").read_text())
B=ROOT/"block0"


def hashfile(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def inventory():
    require(REV==LOCK["revision"],"release")
    for name,sha in LOCK["metadata"].items():
        require(hashfile(ROOT/name)==sha,name)
    index=json.loads((ROOT/"model.safetensors.index.json").read_bytes(),object_pairs_hook=unique)
    cfg=json.loads((ROOT/"config.json").read_bytes())["text_config"]
    require(cfg["layer_types"]==(["linear_attention"]*3+["full_attention"])*10,"attention")
    require(cfg["output_gate_type"]=="sigmoid" and cfg["num_experts_per_tok"]==8,"gates")
    tensors={}
    total=0
    for name,info in LOCK["shards"].items():
        buf=(ROOT/"headers"/(name+".header")).read_bytes()
        require(hashlib.sha256(buf).hexdigest()==info["header"] and
                struct.unpack_from("<Q",buf)[0]+8==len(buf),"header")
        entries=json.loads(buf[8:],object_pairs_hook=unique)
        entries.pop("__metadata__",None)
        cursor=0
        for k,v in sorted(entries.items(),key=lambda pair:pair[1]["data_offsets"][0]):
            a,b=v["data_offsets"]
            require(k not in tensors and index["weight_map"][k]==name,"shard assignment")
            require(a==cursor and b-a==math.prod(v["shape"])*{"BF16":2,"I64":8}[v["dtype"]],"span")
            tensors[k]=dict(shard=name,start=a+len(buf),length=b-a,shape=v["shape"],dtype=v["dtype"])
            cursor=b
        require(len(buf)+cursor==info["size"],"shard size")
        total+=cursor
    require(set(tensors)==set(index["weight_map"]) and total==index["metadata"]["total_size"],"coverage")
    (OUT/"index.json").write_text(json.dumps(tensors,sort_keys=True,indent=2)+"\n")
    subset={k[len(PREFIX):]:v for k,v in tensors.items() if k.startswith(PREFIX)}
    require(set(subset)==set(LOCK["block"]),"block coverage")
    for k,v in subset.items():
        require((B/k).stat().st_size==v["length"] and hashfile(B/k)==LOCK["block"][k] and
                v["dtype"]=="BF16","tensor "+k)
    print("Qwen4",REV,len(tensors),"headers in",len(LOCK["shards"]),"shards",total,"payload bytes")
    print("verified block tensors",len(subset),"source bytes",sum(v["length"] for v in subset.values()))
    return subset


def compile_block():
    OUT.mkdir(parents=True,exist_ok=True)
    require(sys.byteorder=="little","host")
    src=inventory()
    lines=[]
    used=set()
    path=OUT/"block.bf16"
    with path.open("wb") as f:
        def emit(name,keys,dims,lift=None,half=None):
            start=f.tell()
            for k in keys:
                used.add(k)
                if lift:
                    words=array.array("H",(B/k).read_bytes())
                    values=(struct.unpack("<f",struct.pack("<I",w<<16))[0] for w in words)
                    f.write(array.array("f",map(lift,values)).tobytes())
                elif half is not None:
                    require(src[k]["shape"]==[256,1024,2048],"experts")
                    with (B/k).open("rb") as t:
                        for _ in range(256):
                            pair=t.read(4194304)
                            f.write(pair[half*2097152:(half+1)*2097152])
                else:
                    with (B/k).open("rb") as t: shutil.copyfileobj(t,f,8<<20)
            n=f.tell()-start
            require(n==math.prod(dims)*(4 if lift else 2),"shape "+name)
            key=name if name in ("ssm_a","ssm_dt.bias") else name+".weight"
            w,h,e=(list(dims)+[1,1])[:3]
            lines.append('{"blk.0.%s",{%d,%d,%d,%d,%dull,%dull}},'%(key,w,h,e,0 if lift else 30,start,n))
        for part,short in (("attn","attn"),("mlp","ffn")):
            p=part+"_hyper_connection."
            dest="hc_"+short+"_"
            emit(dest+"norm",[p+"hc_norm.weight"],[8192],lambda x:1+x)
            emit(dest+"down_inject",[p+"input_mix_weight_down.weight",p+"block_inject_weight.weight"],[8192,260])
            emit(dest+"up",[p+"input_mix_weight_up.weight"],[256,8192])
        a="linear_attn."
        emit("attn_qkv_gate",[a+"in_proj_"+t+".weight" for t in ("qkv","z")],[2048,12288])
        emit("ssm_beta_alpha",[a+"in_proj_"+t+".weight" for t in ("b","a")],[2048,64])
        emit("ssm_a",[a+"A_log"],[32],lambda x:-math.exp(x))
        for name,key,dims in (("ssm_dt.bias","dt_bias",[32]),("ssm_norm","norm.weight",[128]),
                              ("ssm_conv1d","conv1d.weight",[4,8192])):
            emit(name,[a+key],dims,float)
        emit("ssm_out",[a+"out_proj.weight"],[4096,2048])
        emit("ffn_gate_inp",["mlp.gate.weight"],[2048,256])
        emit("ffn_gate_inp_shexp",["mlp.shared_expert_gate.weight"],[2048,1])
        for i,part in enumerate(("gate","up","down")):
            shape=[512,2048] if i==2 else [2048,512]
            emit("ffn_"+part+"_shexp",["mlp.shared_expert."+part+"_proj.weight"],shape)
            emit("ffn_"+part+"_exps",["mlp.experts."+("down_proj" if i==2 else "gate_up_proj")],
                 shape+[256],half=None if i==2 else i)
    require(used==set(src),"unbound weights")
    s=path.stat()
    stamp=",".join(str(x)+"ull" for x in (s.st_size,s.st_ino,s.st_mtime_ns,s.st_ctime_ns))
    (OUT/"layout.hpp").write_text("constexpr unsigned long long stamp[]={"+stamp+"};\n"+
        "const std::map<std::string,Tensor> tensors={\n"+"\n".join(lines)+"\n};\n")
    print("compiled Qwen4 block 0",len(lines),"bindings",s.st_size,hashfile(path))


if __name__=="__main__":
    compile_block()
