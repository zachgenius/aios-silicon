"""Compile a local original checkpoint or imported graph for this Mac."""
import argparse
from pathlib import Path
import numpy as np
from ir import check
from emit import build


def import_graph(path,example,task,context=None,*,window=False):
    if path.suffix.lower()==".onnx":
        check(context is None,"ONNX step capture unsupported")
        from exchange import read
        return read(path,example),None
    import torch
    import capture
    torch.manual_seed(0)
    torch.set_num_threads(2)
    with torch.no_grad():
        model=capture.load(path,task)
        inputs={k:torch.from_numpy(v) for k,v in example.items()}
        module=model
        if context is not None:
            from step import prepare
            module,inputs=prepare(model,inputs,context,window=window)
        graph=capture.capture(module,inputs)
        return graph,model


def pack(graph,sample):
    check(sample.keys()==graph.inputs.keys(),"sample input names")
    data=[]
    for name,v in graph.inputs.items():
        a=sample[name]
        check(a.shape==v.shape and str(a.dtype)==v.dtype,"sample input type/shape "+name)
        data.append(a.tobytes())
    return b"".join(data)


def export(path,example,task,out,*,storage='source',reuse=True,context=None,opt="plain",prefill=None,archive=False):
    check(prefill is None or context is not None and 2<=prefill<=context,"prefill requires bounded context")
    graph,model=import_graph(path,example,task,context)
    prompt=None
    if prefill is not None:
        import torch
        from step import prompt_graph
        with torch.no_grad():
            prompt=prompt_graph(model,{k:torch.from_numpy(v) for k,v in example.items()},context,prefill)
    if context is None:
        data=pack(graph,example)
    else:
        import struct
        data=struct.pack("<IIq",0,1,int(example["input_ids"].item()))
    build(graph,out,path if storage=='source' else None,reuse=reuse,context=context,opt=opt,prompt=prompt,archive=archive)
    (out/"sample.bin").write_bytes(data)
    return graph,model


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("sample",type=Path,help="NPZ with named inputs at the desired fixed shapes")
    cli.add_argument("destination",type=Path,help="new directory")
    cli.add_argument("--task",choices=("auto","base","causal-lm","image-classification","classification"),default="auto")
    cli.add_argument("--storage",choices=("source","expanded"),default="source",
                     help="preserve exact supported weights or keep captured types")
    cli.add_argument("--no-reuse",action="store_true",help="keep separate storage for all intermediates")
    cli.add_argument("--context",type=int,help="capture a one-token causal step with this cache capacity (2 to 64)")
    cli.add_argument("--archive",action="store_true",help="link strict M3 Max archives, including replay when prefill is linked")
    cli.add_argument("--opt",choices=("plain","fuse","vector","indexed","dense"),default="plain")
    cli.add_argument("--prefill",type=int,help="also compile a fixed-width GPU prompt and link its cache")
    args=cli.parse_args()
    with np.load(args.sample,allow_pickle=False) as f:
        export(args.source,dict(f),args.task,args.destination,storage=args.storage,reuse=not args.no_reuse,context=args.context,opt=args.opt,prefill=args.prefill,archive=args.archive)
