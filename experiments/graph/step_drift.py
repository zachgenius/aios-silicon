"""Trace one native append from a byte-identical source history on both devices."""
from collections import Counter
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer
import torch

import capture
from checked_drift import execute,measure
from checked_holdout import digest
from compiler import pack
from emit import build
from ir import check
from source_order import apply,single_row
from step import prepare


def fixture(model,example,ids):
    state={k:x.clone() for k,x in example.items()}
    past=model(input_ids=ids[:,:1],use_cache=True).past_key_values
    for i,row in enumerate(x for pair in past.to_legacy_cache() for x in pair):
        state[f"state_{i}"][:,:,:1].copy_(row)
    state["input_ids"]=ids[:,1:2]
    state["position"].fill_(1)
    state["mask"][...,2:]=torch.finfo(torch.float32).min
    step=model(input_ids=state["input_ids"],past_key_values=past,use_cache=True)
    rows=[x[:,:,1:2] for pair in step.past_key_values.to_legacy_cache() for x in pair]
    return state,(step.logits,*rows)


def peaks(outputs,source):
    scores,*bank=outputs
    logits,*refs=source
    check(scores.argmax()==logits.argmax(),"decision drift")
    pairs=[measure(a[:,:,1:2],b)[0] for a,b in zip(bank,refs,strict=True)]
    return measure(scores,logits)[0],max(pairs),pairs


def observe(root,g,payload,device):
    p=subprocess.run([(root/"run").resolve(),device],input=payload,capture_output=True,
                     cwd="/",timeout=300,check=True)
    print(device,p.stderr.decode().strip(),hashlib.sha256(p.stdout).hexdigest())
    result={}
    offset=0
    for name,v in g.outputs.items():
        a=np.frombuffer(p.stdout,v.dtype,count=v.count,offset=offset).reshape(v.shape)
        check(np.isfinite(a).all(),"nonfinite "+name)
        result[name]=torch.from_numpy(a.copy())
        offset+=v.size
    check(offset==len(p.stdout),"result size")
    return result


def analyze(ep,state,source,ref,observed,ops,device):
    local={}
    got,_=execute(ep,state,replace=observed,local=local)
    check(local.keys()==observed.keys(),"unmatched dispatch")
    score,cache,pairs=peaks(got,source)
    for i,x in enumerate(got[1:]):
        old=state[f"state_{i}"]
        check(x[:,:,:1].numpy().tobytes()==old[:,:,:1].numpy().tobytes()
              and not x[:,:,2:].count_nonzero(),"state drift")
    print(device,"incremental logits/cache",score,cache,"by layer K/V",list(zip(pairs[::2],pairs[1::2])))
    cumulative={k:measure(x,ref[k])[0] for k,x in observed.items()}
    print(device,"first total error",next(((k,v) for k,v in cumulative.items() if v),None))
    print(device,"local differences",Counter(ops[k] for k,v in local.items() if v))
    for op in sorted({ops[k] for k,v in local.items() if v}):
        keys=[k for k,v in local.items() if v and ops[k]==op]
        print(device,"local",op,"first",keys[0],local[keys[0]],"peak",max((local[k],k) for k in keys))
    # Find where an error grows. The local comparison evaluates the same
    # operation in eager arithmetic with the native dispatch inputs.
    layer=0
    high=0
    for key,err in cumulative.items():
        if ops[key]=="index_copy":
            layer+=1
        if err>high and (err>=2*high or err>=1e-4):
            print(device,"record",key,ops[key],"total",err,"local",local[key],"prior writes",layer)
        high=max(high,err)
    return local


@torch.no_grad()
def main():
    source=Path("models/qwen3")
    torch.set_num_threads(2)
    torch.manual_seed(0)
    print("torch",torch.__version__,{n:digest(source/n) for n in ("config.json","model.safetensors","tokenizer.json")})
    tokenizer=Tokenizer.from_file(str(source/"tokenizer.json"))
    text="Once there was a boy"
    ids=torch.tensor([tokenizer.encode(text,add_special_tokens=False).ids])
    print(text,ids.tolist())
    model=capture.load(source,"auto")
    module,example=prepare(model,dict(input_ids=ids[:,:1]),8)
    ep=torch.export.export(module,(),kwargs=example,strict=False).run_decompositions({})
    labels={}
    ordered=sys.argv[1:]==["--ordered"]
    g=capture.lower_export(ep,example,checked_math=True,labels=labels,position_capacity=8 if ordered else None)
    apply(g,"refined")
    single_row(g)
    if ordered:
        from source_order import ordered_softmax
        ordered_softmax(g)
    state,oracle=fixture(model,example,ids)
    eager,ref=execute(ep,state)
    check(all(torch.equal(x,y) for x,y in zip(eager,module(**state),strict=True)),"adapter replay")
    print("padded eager vs incremental logits/cache",peaks(eager,oracle)[:2])
    # Expose every dispatch and pass the cache as ordinary inputs. This
    # deliberately bypasses the deployed host's in-place state aliasing.
    # A table gather is flattened in the dispatch and viewed at its FX shape.
    g.outputs={labels[y.slot]:y.view(ref[labels[y.slot]].shape) for _,_,y,_ in g.calls}
    ops={labels[y.slot]:op for op,_,y,_ in g.calls}
    check(len(g.outputs)==len(g.calls),"dispatch coverage")
    payload=pack(g,{k:x.numpy() for k,x in state.items()})
    print("input sha256",hashlib.sha256(payload).hexdigest(),"dispatches",len(ops))
    with TemporaryDirectory(dir="build/capture") as tmp:
        root=Path(tmp)/"image"
        build(g,root,source,archive=True)
        cpu=observe(root,g,payload,"cpu")
        gpu=observe(root,g,payload,"gpu")
        analyze(ep,state,oracle,ref,cpu,ops,"cpu")
        analyze(ep,state,oracle,ref,gpu,ops,"gpu")
        diff={k:measure(cpu[k],gpu[k])[0] for k in cpu}
        print("first CPU/Metal difference",next(((k,d) for k,d in diff.items() if d),None))
        print("first differing operations",[(k,ops[k],diff[k]) for k in diff if diff[k]][:15])


if __name__=="__main__":
    main()
