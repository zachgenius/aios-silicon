"""Inputs and independent controls for the two decoder weight interchange tests."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from check_source_capture import review

ROOT=Path(__file__).resolve().parents[1]


def onnx_case(root):
    import onnx
    from onnx import helper as h, numpy_helper, TensorProto as T
    from onnx.reference import ReferenceEvaluator
    (root/"definition.py").write_text("""
class Cell:
    def __init__(self, config):
        self.table = nn.Embedding(config.vocab_size, config.hidden_size)
        self.history = aios_ops.DiagonalState(config.hidden_size)
        self.out = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, **kwargs):
        return CausalLMOutputWithPast(logits=self.out(self.history(self.table(input_ids))))
""")
    config=dict(architectures=["Cell"],num_hidden_layers=1,layer_types=["recurrent"],
                hidden_size=16,vocab_size=32,max_position_embeddings=128)
    rng=np.random.default_rng(628)
    arrays={"table.weight":rng.normal(size=(32,16)),"history.decay":rng.uniform(.1,.8,16),
            "projection":rng.normal(size=(16,32))}
    bindings={"projection":dict(name="out.weight",transpose=True)}
    state=np.zeros((1,1,16),np.float32)
    graph=h.make_graph([h.make_node("Gather",["table.weight","ids"],["x"]),
                        h.make_node("Mul",["memory","history.decay"],["old"]),
                        h.make_node("Add",["old","x"],["updated"]),
                        h.make_node("MatMul",["updated","projection"],["logits"])],
                       "cell",[h.make_tensor_value_info("ids",T.INT64,[1,1]),
                               h.make_tensor_value_info("memory",T.FLOAT,state.shape)],
                       [h.make_tensor_value_info("logits",T.FLOAT,[1,1,32]),
                        h.make_tensor_value_info("updated",T.FLOAT,state.shape)],
                       [numpy_helper.from_array(a.astype("<f4"),k) for k,a in arrays.items()])
    model=h.make_model(graph,opset_imports=[h.make_opsetid("",18)])
    onnx.checker.check_model(model)
    path=root/"cell.onnx"
    onnx.save(model,path)
    ids=[2,7,14,31,0,2,7,8]
    rows=[]
    oracle=ReferenceEvaluator(model)
    for token in ids:
        row,state=oracle.run(None,{"ids":np.array([[token]],np.int64),"memory":state})
        rows.append(row.ravel())
    return path,root/"definition.py",config,bindings,ids,np.stack(rows)


def stories(path,definition):
    # Independent control for stories15M. Operate in GGUF row order, using
    # complex pairs for RoPE and computing all causal positions together.
    import gguf
    g=gguf.GGUFReader(str(path))
    if g.fields["general.architecture"].contents()!="llama" or "llama.attention.head_count_kv" in g.fields:
        raise ValueError("expected stories15M with implicit full head count")
    w={t.name:gguf.quants.dequantize(t.data,t.tensor_type).astype(np.float64) for t in g.tensors}
    def field(key):
        return g.fields["llama."+key].contents()
    heads=field("attention.head_count")
    hidden=field("embedding_length")
    size=hidden//heads
    layers=field("block_count")
    eps=field("attention.layer_norm_rms_epsilon")
    cfg=dict(architectures=["LlamaForCausalLM"],model_type="llama",vocab_size=w["token_embd.weight"].shape[0],
             hidden_size=hidden,intermediate_size=field("feed_forward_length"),num_hidden_layers=layers,
             num_attention_heads=heads,num_key_value_heads=heads,rms_norm_eps=eps,hidden_act="silu",
             attention_bias=False,mlp_bias=False,tie_word_embeddings=False,rope_theta=10000.,
             max_position_embeddings=field("context_length"))
    bindings={"token_embd.weight":"model.embed_tokens.weight","output_norm.weight":"model.norm.weight",
              "output.weight":"lm_head.weight"}
    projections={"attn_q":"self_attn.q_proj","attn_k":"self_attn.k_proj","attn_v":"self_attn.v_proj",
                 "attn_output":"self_attn.o_proj","attn_norm":"input_layernorm",
                 "ffn_norm":"post_attention_layernorm","ffn_up":"mlp.up_proj","ffn_down":"mlp.down_proj",
                 "ffn_gate":"mlp.gate_proj"}
    ids=[1,9038,2501,29892,727,471,263,2217,7826,29889]
    x=w["token_embd.weight"][ids]
    def norm(z):
        return z/np.sqrt(np.mean(z*z,axis=-1,keepdims=True)+eps)
    angles=np.outer(np.arange(len(ids)),10000.**(-np.arange(0,size,2)/size))
    def rotate(z):
        pairs=z.reshape(len(ids),heads,size//2,2)
        y=(pairs[...,0]+1j*pairs[...,1])*np.exp(1j*angles[:,None,:])
        return np.stack((y.real,y.imag),axis=-1).reshape(len(ids),heads,size)
    for i in range(layers):
        for name,target in projections.items():
            spec=dict(name=f"model.layers.{i}.{target}.weight")
            if name in ("attn_q","attn_k"):
                spec["rope_heads"]=heads
            bindings[f"blk.{i}.{name}.weight"]=spec
        def weight(name):
            return w[f"blk.{i}.{name}.weight"]
        a=norm(x)*weight("attn_norm")
        q,k=(rotate(a@weight("attn_"+name).T) for name in ("q","k"))
        v=(a@weight("attn_v").T).reshape(len(ids),heads,size)
        scores=np.einsum("ihd,jhd->hij",q,k)/np.sqrt(size)
        scores[:,np.triu(np.ones((len(ids),len(ids)),bool),1)]=-np.inf
        prob=np.exp(scores-scores.max(-1,keepdims=True))
        y=np.einsum("hij,jhd->ihd",prob/prob.sum(-1,keepdims=True),v)
        x=x+y.reshape(len(ids),hidden)@weight("attn_output").T
        a=norm(x)*weight("ffn_norm")
        gate=a@weight("ffn_gate").T
        x=x+(gate/(1+np.exp(-gate))*(a@weight("ffn_up").T))@weight("ffn_down").T
    rows=norm(x)*w["output_norm.weight"]@w["output.weight"].T
    return path,definition,cfg,bindings,ids,rows


def check_case(work,case,target):
    source,definition,config,bindings,ids,rows=case
    cfg=work/"config.json"
    mapping=work/"bindings.json"
    cfg.write_text(json.dumps(config))
    mapping.write_text(json.dumps(bindings))
    dest=work/"checkpoint"
    tool=ROOT/"aios"
    def ingest():
        # Fail immediately if the input handler tries to import either framework.
        script="import sys,runpy;sys.modules.update(torch=None,transformers=None);sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')"
        return subprocess.run([sys.executable,"-B","-c",script,tool,"ingest",source,"--config",cfg,
            "--bindings",mapping,"--definition",definition,"--raw-ids","--capacity","128","-o",dest],
            text=True,stderr=subprocess.PIPE)
    mapping.write_text(json.dumps({**bindings,"missing-key":"extra.weight"}))
    failed=ingest()
    if not failed.returncode or dest.exists() or "unused input bindings" not in failed.stderr:
        raise ValueError("failure isolation "+failed.stderr[-300:])
    mapping.write_text(json.dumps(bindings))
    result=ingest()
    if result.returncode:
        raise ValueError(result.stderr[-500:])
    pkg=work/"native"
    subprocess.run([sys.executable,tool,"compile",dest,"--graph",dest/"decoder.json",
                    "--target",target,"-o",pkg],check=True)
    meta=json.loads((pkg/"guest.json").read_text())
    ref=work/"control.npz"
    np.savez(ref,ids=ids,logits=rows,source=json.dumps(meta["source"]))
    review(pkg,[ref],None)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("work",type=Path)
    cli.add_argument("--target",choices=("m3-max","linux"),required=True)
    cli.add_argument("--stories",type=Path)
    cli.add_argument("--definition",type=Path)
    args=cli.parse_args()
    work=args.work.resolve()
    work.mkdir(parents=True,exist_ok=False)
    if bool(args.stories)!=bool(args.definition):
        cli.error("use --stories and --definition together")
    case=stories(args.stories,args.definition) if args.stories else onnx_case(work)
    check_case(work,case,args.target)
