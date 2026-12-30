"""Compile and verify a local safetensors forward before publishing its image."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
import transformers
import capture
from compiler import pack
from emit import build
from ir import check


def probes(model,source):
    """Synthetic tensor probes. No tokenizer or image preprocessing is implied."""
    name=model.main_input_name
    cfg=model.config
    rng=np.random.default_rng(411)
    if name=="pixel_values":
        file=source/"preprocessor_config.json"
        pre=json.loads(file.read_text()) if file.is_file() else {}
        size=getattr(cfg,"image_size",None) or pre.get("crop_size") or pre.get("size")
        if isinstance(size,dict):
            size=(size.get("height"),size.get("width"))
        if type(size) is int:
            size=(size,size)
        c=getattr(cfg,"num_channels",None) or len(pre.get("image_mean",[]))
        check(isinstance(size,(tuple,list)) and len(size)==2 and
              all(type(v) is int and 0<v<=4096 for v in size) and type(c) is int and
              0<c<=16 and c*size[0]*size[1]<=2**24,"ambiguous image shape, supply --samples")
        return [{name:rng.standard_normal((1,c,*size),dtype=np.float32)} for _ in range(2)]
    if name=="input_ids":
        vocab=getattr(cfg,"vocab_size",None)
        check(type(vocab) is int and 2<=vocab<2**31,"unknown vocabulary, supply --samples")
        return [{name:rng.integers(vocab,size=(1,5),dtype=np.int64)} for _ in range(2)]
    raise ValueError("unknown input contract, supply --samples")


def read_sample(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def compare(data,refs,outputs,failures=None):
    check(len(refs)==len(outputs),"output count")
    offset=0
    result=[]
    for (ref,logits),v in zip(refs,outputs):
        check(ref.shape==v.shape and str(ref.dtype)==v.dtype,"reference shape or type")
        a=np.frombuffer(data,dtype=v.dtype,count=v.count,offset=offset).reshape(v.shape)
        offset+=v.size
        if v.dtype!="float32":
            check(np.array_equal(a,ref),"integer or boolean mismatch")
            result.append(dict(exact=True))
            continue
        check(np.isfinite(a).all() and np.isfinite(ref).all(),"nonfinite output")
        err=a.astype(np.float64)-ref
        peak=float(np.abs(err).max())
        relative=float(np.linalg.norm(err)/max(np.linalg.norm(ref.astype(np.float64)),1e-12))
        if peak>1e-4 or relative>1e-4:
            message=f"output drift max_abs={peak} relative_l2={relative}"
            if failures is None:
                raise ValueError(message)
            failures.append(message)
        row=dict(max_abs=peak,relative_l2=relative)
        if logits and ref.ndim and ref.shape[-1]>1:
            check(np.array_equal(a.argmax(-1),ref.argmax(-1)),"logit argmax mismatch")
            row["top1_matches"]=True
        result.append(row)
    check(offset==len(data),"output extent")
    return result


def dependencies(binary):
    libs=subprocess.check_output(["otool","-L",binary],text=True).splitlines()[1:]
    check(libs and not any(s in " ".join(libs).lower() for s in
          ("libtorch","libpython","onnxruntime","coreml","mlx.","accelerate.framework")),
          "runtime dependencies")
    return [Path(s.split(" (")[0]).name for s in libs]


def verify(root,g,samples,refs):
    binary=(root/"run").resolve()
    report=dict(libraries=dependencies(binary))
    records=[pack(g,s) for s in samples]
    first=records[0]
    check(2<=len(records)<=63 and len(refs)==len(records),"verification sample count")
    check(any(not np.array_equal(a[0],b[0]) for a,b in zip(*refs[:2],strict=True)),"constant reference")
    width=sum(v.size for v in g.outputs.values())
    report["samples"]=[hashlib.sha256(x).hexdigest() for x in records]
    check(len(set(report["samples"]))==len(records),"duplicate samples")
    jobs=len(records)+1
    payload=b"".join(records+[first])
    failures=[]
    for device in ("cpu","gpu"):
        p=subprocess.run([binary,device],input=payload,capture_output=True,cwd="/",timeout=300)
        print(device,p.stderr.decode()[:1200].strip(),flush=True)
        check(p.returncode==0 and len(p.stdout)==jobs*width,"execution or output size")
        count=jobs if device=="gpu" else 0
        check(f"jobs={jobs} submissions={count} waits={count}".encode() in p.stderr,"submission count")
        check(p.stdout[:width]==p.stdout[-width:],"request contamination")
        report[device]=[compare(p.stdout[i*width:(i+1)*width],r,g.outputs.values(),failures)
                        for i,r in enumerate(refs)]
        print(device,"exact replay",report[device],flush=True)
    check(not failures,"verification rejected "+str(failures))
    (root/"sample.bin").write_bytes(first)
    return report


def reference(model,inputs):
    out=model(**inputs)
    values,_=torch.utils._pytree.tree_flatten(out)
    check(values and all(isinstance(v,torch.Tensor) for v in values),"non-tensor result")
    return [(v.detach().numpy().copy(),v is getattr(out,"logits",None)) for v in values]


@torch.no_grad()
def compile_checked(source,dest,paths=None,validation=(),*,refined=False,context=None,single_row=False,position_tables=False,short_attention=False,fill_context=False,cache_contract="strict",autonomous=False,ordered_simd=False,compact=False):
    check(source.is_dir(),"expected local checkpoint directory")
    check(not dest.exists() and not dest.is_symlink(),"destination already exists")
    check(not ordered_simd or single_row,"ordered SIMD requires --single-row")
    check(not autonomous or (fill_context and context is not None and 2<=context<=16),
          "autonomous replay needs --fill-context and capacity 2..16")
    check(cache_contract=="strict" or cache_contract=="incremental" and context is not None,
          "incremental contract requires a cached program")
    check(len(validation)<=61,"verification request limit")
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model=capture.load(source,"auto")
    samples=[read_sample(p) for p in paths] if paths else probes(model,source)
    check(len(samples)==2,"need two capture samples")
    samples.extend(read_sample(p) for p in validation)
    tensors=[{k:torch.from_numpy(v.copy()) for k,v in s.items()} for s in samples]
    check(not fill_context or context is not None and 2<=context<=16,"fill requires --context 2..16")
    module,example=model,tensors[0]
    if context is not None:
        from checked_state import prepare_steps,verify_steps
        module,example=prepare_steps(model,tensors,context)
    ep=torch.export.export(module,(),kwargs=example,strict=False).run_decompositions({})
    counts=Counter(str(n.target) for n in ep.graph.nodes if n.op=="call_function")
    print("operators",dict(counts),flush=True)
    print("inputs",[(k,list(v.shape),str(v.dtype)) for k,v in samples[0].items()],flush=True)
    check(not position_tables or context is not None,"position tables require --context")
    g=capture.lower_export(ep,example,checked_math=True,
                           position_capacity=context if position_tables else None)
    if refined:
        from source_order import apply
        apply(g,"refined")
    if short_attention:
        from source_order import short_attention as lower_attention
        check(context is not None and 2<=context<=16,"short attention requires --context 2..16")
        lower_attention(g)
    if single_row:
        from source_order import single_row as lower_rows
        lower_rows(g,simd=ordered_simd)
    if compact:
        from optimize import checked_compact
        g=checked_compact(g)
    if context is None:
        check(len({hashlib.sha256(pack(g,s)).digest() for s in samples})==len(samples),
              "need distinct inputs with the captured contract")
        refs=[reference(model,s) for s in tensors]
    files={}
    for p in sorted(source.iterdir()):
        if p.name in ("config.json","preprocessor_config.json") or p.name.endswith((".safetensors",".safetensors.index.json")):
            with p.open("rb") as f:
                files[p.name]=hashlib.file_digest(f,"sha256").hexdigest()
    print("checkpoint",files,flush=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        root=Path(temp)/"image"
        build(g,root,source,archive=True,context=context,autonomous=autonomous)
        if context is None:
            report=verify(root,g,samples,refs)
        else:
            report=verify_steps(root,model,tensors,dependencies(root/"run"),
                                fill_context=fill_context,contract=cache_contract)
        report.update(checkpoint=files,operators=counts,checked_math=g.checked_math,
                      refined=refined,single_row=single_row,position_tables=position_tables,
                      short_attention=short_attention,torch=torch.__version__,
                      transformers=transformers.__version__,numpy=np.__version__)
        (root/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
        print("verified",report["libraries"],report.get("samples",report.get("request_sha256")),flush=True)
        check(not dest.exists() and not dest.is_symlink(),"destination already exists")
        root.rename(dest)
    print("published",dest,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("destination",type=Path)
    cli.add_argument("--samples",nargs=2,type=Path,metavar=("A.npz","B.npz"))
    cli.add_argument("--validate",type=Path,action="append",default=[],
                     help="additional named NPZ input required to pass before publication (repeatable)")
    cli.add_argument("--refined",action="store_true",
                     help="use the experimental mean, reciprocal square root and SiLU arithmetic")
    cli.add_argument("--context",type=int,help="check a bounded dense cache with two token prompts (2 to 64 positions)")
    cli.add_argument("--compact",action="store_true",help="remove identity views and fuse ordered products")
    cli.add_argument("--ordered-simd",action="store_true",help="parallelize ordered single-row BF16 or FP16 projections")
    cli.add_argument("--single-row",action="store_true",help="use experimental one-row projection reductions")
    cli.add_argument("--position-tables",action="store_true",help="precompute bounded position-only sin and cos")
    cli.add_argument("--short-attention",action="store_true",help="match short attention reductions at live widths up to 16")
    cli.add_argument("--fill-context",action="store_true",help="verify through the last position and reject overflow")
    cli.add_argument("--cache-contract",choices=("strict","incremental"),default="strict",
                     help="choose the numerical reference for cache publication")
    cli.add_argument("--autonomous",action="store_true",help="verify single-submission Metal generation")
    args=cli.parse_args()
    print("versions",torch.__version__,transformers.__version__,np.__version__,flush=True)
    compile_checked(args.source,args.destination,args.samples,args.validate,refined=args.refined,context=args.context,
                    single_row=args.single_row,position_tables=args.position_tables,short_attention=args.short_attention,
                    fill_context=args.fill_context,cache_contract=args.cache_contract,autonomous=args.autonomous,ordered_simd=args.ordered_simd,compact=args.compact)
