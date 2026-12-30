"""Normalize named weights into a verified static decoder. Never execute input graphs."""
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from build import digest
from decoder_graph import freeze, sources, thaw, LIMIT
from ir import check


def weights(path):
    if path.suffix.lower()==".onnx":
        import onnx
        model=onnx.load(path,load_external_data=False)
        check(not model.graph.sparse_initializer,"sparse ONNX initializer")
        for t in model.graph.initializer:
            check(not t.external_data and t.data_location==onnx.TensorProto.DEFAULT,
                  "external ONNX data unsupported")
            yield t.name,onnx.numpy_helper.to_array(t)
    elif path.suffix.lower()==".gguf":
        import gguf
        for t in gguf.GGUFReader(str(path)).tensors:
            shape=tuple(map(int,t.shape[::-1]))
            kind=t.tensor_type.name
            if kind=="Q8_0":
                # One FP16 scale for every 32 signed samples. Decoding does not
                # reconstruct information lost when the checkpoint was quantized.
                check(shape[-1]%32==0,"unaligned Q8_0 width")
                raw=t.data.view(np.uint8).reshape(-1,34)
                scales=raw[:,:2].copy().view("<f2").astype("<f4")
                a=scales*raw[:,2:].view(np.int8)
            elif kind in ("F16","F32"):
                a=t.data
            elif kind=="BF16":
                a=(t.data.view("<u2").astype("<u4")<<16).view("<f4")
            else:
                raise ValueError("unsupported GGUF encoding "+kind)
            yield t.name,a.reshape(shape)
    else:
        raise ValueError("expected .onnx or .gguf")


def transform(a, spec):
    if isinstance(spec,str):
        spec={"name":spec}
    check(isinstance(spec,dict) and "name" in spec and spec.keys()<={"name","transpose","rope_heads"},
          "expected name and optional transpose or rope_heads")
    name=spec["name"]
    check(isinstance(name,str) and name and name!="__metadata__", "invalid destination tensor")
    transpose=spec.get("transpose",False)
    check(type(transpose) is bool and (not transpose or a.ndim==2),"invalid matrix transpose")
    if transpose:
        a=a.T
    if "rope_heads" in spec:
        n=spec["rope_heads"]
        check(type(n) is int and n>0 and a.ndim in (1,2) and a.shape[0]%(2*n)==0,"rotary row layout")
        a=a.reshape(n,a.shape[0]//(2*n),2,*a.shape[1:]).swapaxes(1,2).reshape(a.shape)
    if str(a.dtype)=="bfloat16":
        a=a.astype("<f4")
    check(a.dtype in (np.dtype("<f2"),np.dtype("<f4")) and a.size>0 and np.isfinite(a).all(),
          "expected finite floating-point weights for "+name)
    return name,np.ascontiguousarray(a)


def unique(pairs):
    d=dict(pairs)
    check(len(d)==len(pairs),"duplicate binding")
    return d


def normalize(path, dest, bindings):
    table={}
    seen=set()
    with tempfile.TemporaryFile(dir=dest.parent) as data:
        for key,a in weights(path):
            check(key and key not in seen,"duplicate source tensor")
            seen.add(key)
            spec=bindings.get(key,key)
            if spec is None:
                continue
            name,a=transform(a,spec)
            check(name not in table,"duplicate destination tensor "+name)
            start=data.tell()
            a.tofile(data)
            table[name]=dict(dtype="F16" if a.itemsize==2 else "F32",shape=a.shape,
                             data_offsets=[start,data.tell()])
        check(table and bindings.keys()<=seen,"missing or unused input bindings")
        header=json.dumps(table,separators=(",",":")).encode()
        header+=b" "*(-len(header)%8)
        check(len(header)<=LIMIT,"normalized header too large")
        data.seek(0)
        with dest.open("xb") as out:
            out.write(len(header).to_bytes(8,"little")+header)
            shutil.copyfileobj(data,out,1<<20)
    return len(table)


def ingest(args):
    files={k:getattr(args,k) for k in ("source","config","definition","bindings","tokenizer")
           if getattr(args,k) is not None}
    def hashes():
        return {k:digest(p) for k,p in files.items()}
    initial=hashes()
    bindings=json.loads(args.bindings.read_text(),object_pairs_hook=unique) if args.bindings else {}
    check(isinstance(bindings,dict),"expected a tensor mapping")
    out=args.output.absolute()
    check(not os.path.lexists(out),"output already exists")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest=Path(tmp)/"checkpoint"
        dest.mkdir()
        shutil.copyfile(args.config,dest/"config.json")
        if args.tokenizer:
            shutil.copyfile(args.tokenizer,dest/"tokenizer.json")
        else:
            (dest/"tokenizer.json").write_text("{}")
        n=normalize(args.source,dest/"model.safetensors",bindings)
        graph=dest/"decoder.json"
        freeze(dest,graph,args.capacity,args.definition)
        thaw(graph,dest,sources(dest),args.capacity)
        check(hashes()==initial,"inputs changed during import")
        report=dict(inputs=initial,format=args.source.suffix.lower(),raw_ids=args.raw_ids,
                    tensors=n,graph=digest(graph),checkpoint=sources(dest))
        (dest/"import.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
        check(not os.path.lexists(out),"output already exists")
        dest.rename(out)
    print("Imported",n,"weights and checked graph",out/"decoder.json")
