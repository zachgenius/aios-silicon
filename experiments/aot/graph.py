"""AOT frontend for the pinned BF16 Qwen3 release. No inference libraries."""
from pathlib import Path
import hashlib
import json
import mmap
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"qwen"))
import compile as source
from compile import require, unique

ROOT=Path("build/aot/qwen")
CONFIG=dict(model_type="qwen3",hidden_size=1024,intermediate_size=3072,
            num_attention_heads=16,num_key_value_heads=8,head_dim=128,
            num_hidden_layers=28,vocab_size=151936,tie_word_embeddings=True,
            torch_dtype="bfloat16",rms_norm_eps=1e-6,rope_theta=1000000,
            hidden_act="silu",attention_bias=False,use_sliding_window=False)


BIG=dict(CONFIG,hidden_size=4096,intermediate_size=12288,num_attention_heads=32,
         num_hidden_layers=36,tie_word_embeddings=False)


def schema(c):
    d,h=c["hidden_size"],c["intermediate_size"]
    q=c["num_attention_heads"]*128
    kv=c["num_key_value_heads"]*128
    out={"model.embed_tokens.weight":[c["vocab_size"],d]}
    for i in range(c["num_hidden_layers"]):
        for (_,name,_),dims in zip(source.LAYER,
                ([d],[q,d],[kv,d],[kv,d],[128],[128],[d,q],[d],[h,d],[h,d],[d,h]),strict=True):
            out[f"model.layers.{i}.{name}.weight"]=dims
    out["model.norm.weight"]=[d]
    if not c["tie_word_embeddings"]:
        out["lm_head.weight"]=[c["vocab_size"],d]
    return out


def graph(c,tensors,identity=None):
    spec={k:c[k] for k in CONFIG}
    require(spec in (CONFIG,BIG),"unsupported Qwen3 configuration")
    require(set(tensors)==set(schema(c)),"unexpected image")
    d,h,v=c["hidden_size"],c["intermediate_size"],c["vocab_size"]
    q=c["num_attention_heads"]*c["head_dim"]
    kv=c["num_key_value_heads"]*c["head_dim"]
    layers=c["num_hidden_layers"]
    ops=[]
    writers={}
    def op(kind,reads,writes,weights=(),layer=None):
        for key in weights:
            require(key in tensors,"unbound weight "+key)
        deps=[]
        for name in reads:
            if name in writers:
                deps.append(writers[name])
            else:
                require(name=="tape","uninitialized "+name)
        idx=len(ops)
        ops.append(dict(id=idx,op=kind,layer=layer,reads=reads,writes=writes,
                        weights=list(weights),depends=sorted(set(deps))))
        for name in writes:
            writers[name]=idx

    table="model.embed_tokens.weight"
    op("embedding",["tape"],["x"],[table])
    for i in range(layers):
        p=f"model.layers.{i}."
        def emit(kind,inputs,outputs,*names):
            op(kind,inputs,outputs,[p+name+".weight" for name in names],i)
        emit("norm",["x"],["tmp"],"input_layernorm")
        emit("qkv",["tmp"],["qkv"],"self_attn.q_proj","self_attn.k_proj","self_attn.v_proj")
        emit("rotate_store",["qkv","tape"],["qkv","cache"],"self_attn.q_norm","self_attn.k_norm")
        emit("attention",["qkv","cache","tape"],["att"])
        emit("residual",["att","x"],["x"],"self_attn.o_proj")
        emit("norm",["x"],["tmp"],"post_attention_layernorm")
        emit("gate_up",["tmp"],["ff"],"mlp.gate_proj","mlp.up_proj")
        emit("swiglu",["ff"],["ff"])
        emit("residual",["ff","x"],["x"],"mlp.down_proj")
    op("advance",["tape"],["tape"])
    prefix=len(ops)
    op("norm",["x"],["tmp"],["model.norm.weight"])
    op("head",["tmp"],["logits"],[table if c["tie_word_embeddings"] else "lm_head.weight"])
    op("top_tiles",["logits"],["partials"])
    op("top_id",["logits","partials"],["chosen"])
    op("commit",["chosen","tape","logits"],["tape","ranges","capture"])
    require(set(tensors)=={k for node in ops for k in node["weights"]},"unused weight")
    if identity is None:
        require(spec==CONFIG,"missing sharded checkpoint identity")
        identity=(source.HASHES["model.safetensors"],source.HASHES["config.json"])
    return dict(spec=spec,format="aios-qwen3-bf16-1",operations=ops,tensors=tensors,prefix=prefix,
                limits=dict(positions=128,outputs=64),cache=dict(shape=[layers,128,2,kv],bytes=layers*128*2*kv*4),
                scratch_bytes=dict(x=d*4,tmp=d*4,qkv=(q+2*kv)*4,att=q*4,ff=2*h*4),
                vocab=v,source=identity[0],config=identity[1])


def build():
    ROOT.mkdir(parents=True,exist_ok=True)
    for name,sha in source.HASHES.items():
        with (source.SOURCE/name).open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==sha,name)
    c=json.loads((source.SOURCE/"config.json").read_bytes(),object_pairs_hook=unique)
    with (source.SOURCE/"model.safetensors").open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        tensors=source.compile_image(data,ROOT)
    program=graph(c,tensors)
    path=ROOT/"graph.json"
    path.write_text(json.dumps(program,sort_keys=True,indent=2)+"\n")
    print("E76",program["source"],len(tensors),"unique tensors",len(program["operations"]),
          "operations",program["prefix"],"prefix",hashlib.sha256(path.read_bytes()).hexdigest())
    return program


if __name__=="__main__":
    build()
