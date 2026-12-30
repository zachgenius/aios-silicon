"""Locate divergence using generated CPU and Metal values at dispatch boundaries."""
from collections import Counter
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.fx.node import map_arg

import capture
from checked_holdout import PROMPTS,digest
from emit import build
from ir import check


def execute(ep,inputs,*,wide=False,replace=None,local=None):
    """Replay the frozen ATen graph. Widen float operations including explicit casts."""
    env={}
    specs=iter(ep.graph_signature.input_specs)
    result={}
    for node in ep.graph.nodes:
        if node.op=="output":
            outputs=tuple(env[n] for n in node.args[0])
            return (outputs[0] if len(outputs)==1 else outputs),result
        if node.op=="placeholder":
            spec=next(specs)
            if spec.kind.name=="USER_INPUT":
                y=inputs[spec.arg.name]
            else:
                y=(ep.state_dict if spec.target in ep.state_dict else ep.constants)[spec.target]
            if wide and y.is_floating_point():
                y=y.double()
        else:
            check(node.op=="call_function","unexpected graph node")
            if str(node.target).startswith("aten._assert_tensor_metadata."):
                continue
            args,kw=map_arg((node.args,node.kwargs),env.__getitem__)
            if wide:
                args,kw=torch.utils._pytree.tree_map(
                    lambda a:torch.float64 if a is torch.float32 else a,(args,kw))
            y=node.target(*args,**kw)
            if wide and y.is_floating_point():
                check(y.dtype==torch.float64,"unwidened "+node.name)
            if replace is not None and node.name in replace:
                observed=replace[node.name]
                check(y.shape==observed.shape and y.dtype==observed.dtype,"dispatch mismatch "+node.name)
                local[node.name]=float((observed-y).abs().max())
                y=observed
            result[node.name]=y
        env[node]=y
    raise ValueError("missing result")


def measure(actual,ref):
    err=(actual.double()-ref.double()).abs()
    return float(err.max()),float(torch.linalg.vector_norm(err)/torch.linalg.vector_norm(ref.double()).clamp_min(1e-12))


def analyze(ep,ids,eager,observed,ops,device):
    inputs={"input_ids":ids}
    exact,ref=execute(ep,inputs)
    check(torch.equal(exact,eager),"ATen differs from eager")
    hi,wide=execute(ep,inputs,wide=True)
    local={}
    got,_=execute(ep,inputs,replace=observed,local=local)
    check(len(local)==len(observed),"unmatched dispatch")
    rows=[]
    for key,v in observed.items():
        if v.dtype==torch.float32:
            peak,rel=measure(v,ref[key])
            rows.append((key,peak,rel,local[key]))
    print(device,"first nonzero, first abs>1e-4, first relative>1e-5, largest absolute")
    for row in (next((r for r in rows if r[1]),None),next((r for r in rows if r[1]>1e-4),None),
                next((r for r in rows if r[2]>1e-5),None),max(rows,key=lambda r:r[1])):
        if row:
            key,peak,rel,introduced=row
            print(key,ops[key],"shape",list(ref[key].shape),"peak %.7g relative %.7g local %.7g"%(peak,rel,introduced),
                  "native64 %.7g eager64 %.7g"%(measure(observed[key],wide[key])[0],measure(ref[key],wide[key])[0]))
        else:
            print("none")
    print("nonzero local errors",Counter(ops[k] for k in local if local[k]))
    print("relative peaks",[(k,round(rel,9)) for k,_,rel,_ in sorted(rows,key=lambda r:-r[2])[:5]])
    print("last projection local",rows[-1][-1],"logits versus eager",measure(got,eager),
          "native vs fp64",measure(got,hi),"eager vs fp64",measure(eager,hi))
    peak=(got-eager).abs().flatten().argmax().item()
    print("worst row/index",divmod(peak,got.shape[-1]),"native, eager, fp64",
          [float(t.flatten()[peak]) for t in (got,eager,hi)],"top1",torch.equal(got.argmax(-1),eager.argmax(-1)))
    check(torch.isfinite(got).all() and torch.isfinite(hi).all(),"nonfinite logits")


@torch.no_grad()
def main():
    source=Path("models/graphs/smollm2")
    print("torch",torch.__version__,"checkpoint",digest(source/"model.safetensors"),"tokenizer",digest(source/"tokenizer.json"))
    torch.set_num_threads(2)
    model=capture.load(source,"auto")
    tokenizer=Tokenizer.from_file(str(source/"tokenizer.json"))
    tokens=[torch.tensor([tokenizer.encode(p,add_special_tokens=False).ids]) for p in PROMPTS]
    samples=dict(input_ids=tokens[0])
    ep=torch.export.export(model,(),kwargs=samples,strict=False).run_decompositions({})
    labels={}
    g=capture.lower_export(ep,samples,checked_math=True,labels=labels)
    if len(sys.argv)>1:
        from source_order import apply
        apply(g,sys.argv[1])
    check(g.outputs["0"]==g.calls[-1][2],"final dispatch")
    g.outputs={labels[y.slot]:y for op,_,y,_ in g.calls}
    ops={labels[y.slot]:op for op,_,y,_ in g.calls}
    check(len(g.outputs)==len(g.calls),"dispatch coverage")
    width=sum(v.size for v in g.outputs.values())
    print("retained",len(ops),"dispatch results",width,"bytes",Counter(ops.values()))
    with TemporaryDirectory(dir="build/capture") as tmp:
        root=Path(tmp)/"image"
        build(g,root,source,archive=True)
        payload=b"".join(ids.numpy().tobytes() for ids in tokens)
        for device in ("cpu","gpu"):
            p=subprocess.run([(root/"run").resolve(),device],input=payload,capture_output=True,
                             cwd="/",timeout=300,check=True)
            print(device,p.stderr.decode().strip(),hashlib.sha256(p.stdout).hexdigest())
            check(len(p.stdout)==len(tokens)*width,"result size")
            for j,ids in enumerate(tokens):
                values={}
                offset=j*width
                for name,v in g.outputs.items():
                    a=np.frombuffer(p.stdout,v.dtype,count=v.count,offset=offset).reshape(v.shape)
                    values[name]=torch.from_numpy(a.copy())
                    offset+=v.size
                print(PROMPTS[j],ids.tolist())
                analyze(ep,ids,model(input_ids=ids).logits,values,ops,device)


if __name__=="__main__":
    main()
