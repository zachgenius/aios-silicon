"""Pin one trusted Qwen4 GGUF and compile tensor bindings and raw BPE data."""
import hashlib
import json
import os
from pathlib import Path
import struct

ROOT=Path("build/q4")
ROOT.mkdir(exist_ok=True,parents=True)
SHA="1e523f5120dcb25f41ecdb58d0a0fef827fcf00037b96681dc2f8cddb897d8b9"


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def stamp(f):
    st=os.fstat(f.fileno())
    return st.st_size,st.st_ino,st.st_mtime_ns,st.st_ctime_ns


def compile_model(f):
    sig=stamp(f)
    require(sig[0]==53476233504,"size")
    require(hashlib.file_digest(f,"sha256").hexdigest()==SHA,"checkpoint hash")
    f.seek(0)
    def num(fmt):
        return struct.unpack("<"+fmt,f.read(struct.calcsize("<"+fmt)))[0]
    def string():
        return f.read(num("Q")).decode()
    def get(t):
        if t==8:
            return string()
        if t==9:
            a,n=num("I"),num("Q")
            return [get(a) for _ in range(n)]
        return num("BbHhIif?xxQqd"[t])
    require(f.read(4)==b"GGUF" and num("I")==3,"GGUF v3")
    count,fields=num("Q"),num("Q")
    m={string():get(num("I")) for _ in range(fields)}
    require(m["general.architecture"]=="qwen4exp" and m["qwen4exp.block_count"]==41 and
            m["qwen4exp.nextn_predict_layers"]==1 and m["qwen4exp.ple.layers"]==[1] and
            m["qwen4exp.attention.recurrent_layers"][:40]==[True,True,True,False]*10 and
            m["qwen4exp.attention.indexer.top_k"]>=128,"unexpected architecture")
    tensors={}
    for _ in range(count):
        name=string()
        shape=[num("Q") for _ in range(num("I"))]
        kind,offset=num("I"),num("Q")
        require(name not in tensors and 1<=len(shape)<=3,"tensor")
        tensors[name]=(shape+[1]*(3-len(shape)),kind,offset)
    base=(f.tell()+31)//32*32
    lines=["// Generated for one verified local checkpoint.",
           "constexpr unsigned long long stamp[]={"+",".join(str(v)+"ull" for v in sig)+"};"]
    for var,key in (("multipliers","layer_multipliers"),("offsets","head_offsets"),("sizes","head_vocab_sizes")):
        vals=m["qwen4exp.ple."+key]
        require(len(vals)==(3 if var=="multipliers" else 16),"PLE metadata")
        lines.append("constexpr unsigned long long "+var+"[]={"+",".join(str(v)+"ull" for v in vals)+"};")
    lines.append("const std::map<std::string,Tensor> tensors={")
    last=0
    for name,(shape,kind,off) in sorted(tensors.items(),key=lambda x:x[1][2]):
        block,size={0:(1,4),8:(32,34),12:(256,144),14:(256,210),30:(1,2)}[kind]
        w,h,n=shape
        length=w//block*size*h*n
        require(w%block==0 and min(shape)>0 and off%32==0 and off>=last and
                base+off+length<=sig[0],name)
        last=off+length
        lines.append('{"%s",{%d,%d,%d,%d,%dull,%dull}},'%(name,w,h,n,kind,base+off,length))
    lines.append("};")
    require(stamp(f)==sig,"checkpoint changed during compilation")
    (ROOT/"layout.hpp").write_text("\n".join(lines)+"\n")
    tok={key:m["tokenizer.ggml."+key] for key in ("tokens","merges","token_type")}
    require(len(tok["tokens"])==248320 and m["tokenizer.ggml.eos_token_id"]==248046,"vocabulary")
    (ROOT/"bpe.json").write_text(json.dumps(tok))
    print("E52 sha256",SHA,"bytes",sig[0],"tensors",count,"target=40 nextn=1 vocab=248320")


if __name__=="__main__":
    with open(os.environ["Q4_MODEL"],"rb") as f:
        compile_model(f)
