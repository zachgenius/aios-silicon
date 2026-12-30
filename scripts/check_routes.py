"""Offline router oracle, then Linux-only taps on a temporary copy of a trusted guest."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from check_source_capture import metadata, request_abi, require, response

ROOT=Path(__file__).resolve().parents[1]
BM=ROOT/"experiments"/"baremetal"


def fixture(dest,shared=False):
    """Small native stacked layout control. Only this setup step needs the ML packages."""
    import torch
    from transformers import MixtralConfig, MixtralForCausalLM
    torch.manual_seed(630)
    cfg=MixtralConfig(vocab_size=32000,hidden_size=64,num_hidden_layers=2,
        intermediate_size=128,num_attention_heads=4,num_key_value_heads=2,
        num_local_experts=4,num_experts_per_tok=2,max_position_embeddings=128,sliding_window=None)
    model=MixtralForCausalLM
    if shared:
        from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM
        torch.manual_seed(640)
        model=Qwen2MoeForCausalLM
        cfg=Qwen2MoeConfig(vocab_size=32000,hidden_size=64,num_hidden_layers=3,intermediate_size=128,
            num_attention_heads=4,num_key_value_heads=2,num_experts=5,num_experts_per_tok=3,
            norm_topk_prob=True,mlp_only_layers=[1],moe_intermediate_size=64,
            shared_expert_intermediate_size=128,max_position_embeddings=128)
    dest.mkdir(parents=True,exist_ok=False)
    model(cfg).half().eval().save_pretrained(dest)
    (dest/"tokenizer.json").write_text("{}")


def ablate(model,tokens,lengths,baseline):
    """Perturb a single operation in the offline FP32 reference, with fixed weights."""
    def normalize(module,inputs):
        x,ids,weights=inputs
        return x,ids,weights/weights.sum(dim=-1,keepdim=True)

    def disable(module,inputs,out):
        return out.new_zeros(out.shape)

    rows=np.asarray(lengths)-1
    for label in ("renormalize","disable_shared"):
        handles=[]
        for name,module in model.named_modules():
            if label=="renormalize" and name.endswith(".mlp.experts"):
                handles.append(module.register_forward_pre_hook(normalize))
            if label=="disable_shared" and name.endswith(".mlp.shared_expert"):
                handles.append(module.register_forward_hook(disable))
        try:
            require(handles,"no ablation targets")
            pred=model(tokens,use_cache=False,output_router_logits=False)
            scores=pred.logits[0,rows].float().numpy()
        finally:
            for h in handles:
                h.remove()
        diff=scores.astype(np.float64)-baseline
        require(np.isfinite(diff).all(),"invalid ablation")
        print(json.dumps(dict(ablation=label,layers=len(handles),prefixes=len(rows),
            changed_ids=int((scores.argmax(1)!=baseline.argmax(1)).sum()),
            peak=float(abs(diff).max()),max_rms=float(np.sqrt((diff**2).mean(1)).max()))))


def oracle(source,prefix,dest,controls=False):
    import torch
    from transformers import AutoModelForCausalLM
    sys.path.insert(0,str(ROOT/"experiments"/"freestanding"))
    from survey import sources
    torch.set_num_threads(3)
    origin=sources(source)
    with np.load(prefix,allow_pickle=False) as ref:
        ids=ref["ids"]
        if controls:
            lengths,baseline=ref["lengths"],ref["logits"]
        require(origin==json.loads(ref["source"].item()),"different prefix source")
    model,loading=AutoModelForCausalLM.from_pretrained(str(source),dtype=torch.float32,
        output_loading_info=True, local_files_only=True,trust_remote_code=False,
        attn_implementation="eager",experts_implementation="eager",use_safetensors=True)
    require(not any(loading.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")),
            "incomplete expert checkpoint")
    model.eval()
    k=model.config.num_experts_per_tok
    with torch.no_grad():
        # Inspect actual inputs to eager expert banks, including any selected-set
        # normalization. Do not derive expected weights using a config switch.
        routed,shared,handles,grouped=[],[],[],[]
        def grouped_router(module,inputs,out):
            # Earlier eager routers group the chosen token rows by expert.
            if len(out)==5:
                permutation,tokens,weights,counts,logits=out
                require(torch.equal(tokens,permutation//k),"unexpected grouped tokens")
                ids=torch.repeat_interleave(torch.arange(len(counts)),torch.tensor(counts))
                inverse=permutation.argsort()
                grouped.append(logits)
                routed.append((ids[inverse].reshape(-1,k),weights[inverse].reshape(-1,k)))
        def bank(module,inputs):
            _,index,score=inputs
            routed.append((index.clone(),score.clone()))
        def gate(module,inputs,out):
            shared.append(out.sigmoid().squeeze(-1))
        for name,module in model.named_modules():
            if name.endswith(".router"):
                handles.append(module.register_forward_hook(grouped_router))
            if name.endswith(".experts"):
                handles.append(module.register_forward_pre_hook(bank))
            if name.endswith(".mlp.shared_expert_gate"):
                handles.append(module.register_forward_hook(gate))
        try:
            result=model(torch.tensor([ids.tolist()]),use_cache=False,output_router_logits=True)
        finally:
            for h in handles:
                h.remove()
        logits=torch.stack(grouped or result.router_logits,dim=1)
        n,layers,e=logits.shape
        require(n==len(ids) and 0<layers==len(routed)<=model.config.num_hidden_layers
                and len(shared) in (0,layers),"unexpected router output")
        index,scores=(torch.stack(group,dim=1) for group in zip(*routed))
        gates=torch.stack(shared,dim=1) if shared else torch.empty(n,0)
        probs=logits.float().softmax(-1)
        require(index.shape==scores.shape==(n,layers,k)
                and (torch.equal(index,probs.topk(k).indices) or torch.equal(index,logits.topk(k).indices)),
                "reference router ordering")
        if controls:
            require(shared and np.array_equal(result.logits[0,lengths-1].numpy(),baseline),
                    "reference changed before ablation, regenerate with --eager-experts")
            ablate(model,torch.tensor([ids.tolist()]),lengths,baseline)
        # Also check a short autonomous continuation against repeated eager forwards.
        sequence=ids[:7].tolist()
        for _ in range(8):
            pred=model(torch.tensor([sequence]),use_cache=False,output_router_logits=False)
            sequence.append(int(pred.logits[0,-1].argmax()))
    require(origin==sources(source),"source changed")
    with dest.open("xb") as f:
        np.savez(f,source=json.dumps(origin),ids=ids,index=index.numpy(),scores=scores.numpy(),
                 gates=gates.numpy(),probs=probs.numpy(),generated=sequence[7:],last=result.logits[0,-1].numpy())
    print("reference",list(logits.shape),"top",k,"continuation",sequence[7:])


def storage(source,pkg):
    """Audit the single-shard BF16 controls by emitted address, independently of graph bindings."""
    sys.path.insert(0,str(ROOT/"experiments"/"freestanding"))
    from survey import sources
    meta=metadata(pkg)
    require(meta["source"]==sources(source),"storage source mismatch")
    config=json.loads((source/"config.json").read_text())
    layers,experts=config["num_hidden_layers"],config["num_experts"]
    h,f=config["hidden_size"],config["moe_intermediate_size"]
    code=(pkg/"program.inc").read_text()
    def offsets(body):
        fn,=re.findall(r"^static .*?void (fn\d+)\(.*?BFloat c\{.*?"+re.escape(body),code,re.M)
        found=re.findall(rf"^    {fn}\(m\+\d+,m\+\d+,m\+(\d+),m\+\d+,err\);",code,re.M)
        require(len(found)==layers,"expected one BF16 bank per layer")
        return list(map(int,found))
    packed=offsets("float gate=0,up=0;")
    down=offsets("sum+=v*b[2*j+1]")
    total=count=0
    with (source/"model.safetensors").open("rb") as src,(pkg/"data.bin").open("rb") as out:
        size=int.from_bytes(src.read(8),"little")
        require(0<size<=16<<20,"tensor header")
        table=json.loads(src.read(size))
        for layer in range(layers):
            for expert in range(experts):
                start=f"model.layers.{layer}.mlp.experts.{expert}."
                stride=h*f*2
                gate=packed[layer]+expert*2*stride
                for name,addr,shape in (("gate",gate,[f,h]),("up",gate+stride,[f,h]),
                                        ("down",down[layer]+expert*stride,[h,f])):
                    key=start+name+"_proj.weight"
                    entry=table[key]
                    lo,hi=entry["data_offsets"]
                    require(entry["dtype"]=="BF16" and entry["shape"]==shape and
                            0<=lo<hi and hi-lo==stride,"expert storage shape")
                    src.seek(8+size+lo)
                    out.seek(addr)
                    original=src.read(stride)
                    require(len(original)==stride and original==out.read(stride),key)
                    count+=1
                    total+=stride
    print(json.dumps(dict(expert_slots=layers*experts,matrices=count,verified_bytes=total)))


def instrument(code,layers,e,k,shared):
    # Identify the emitted top-k kernel, then intercept its checked destination.
    # No change to the original image, request record, or the production launcher.
    functions=re.findall(r"^static .*?void (fn\d+)\(.*?bool used\[(\d+)\]=.*?for\(uint j=0;j<(\d+);",code,re.M)
    require(len(functions)==1 and tuple(map(int,functions[0][1:]))==(e,k),"unexpected router kernel")
    fn=functions[0][0]
    pattern=rf"^    {fn}\(m\+\d+,m\+(\d+),err\); if\(\*err\)return;$"
    def tap(match):
        return match[0]+f" if(write(1,m+{int(match[1])},{8*k})!={8*k}){{bad(err);return;}}"
    body,count=re.subn(pattern,tap,code,flags=re.M)
    require(count==layers,"unexpected router call count")
    if shared:
        gate,=re.findall(r"^static .*?void (fn\d+)\(.*?i<1;.*?o\[i\]=1\.f/\(1\.f\+exp\(-x\)\);",code,re.M)
        order=re.findall(rf"^    ({fn}|{gate})\(",code,re.M)
        require(order==[fn,gate]*layers,"unexpected shared gate order")
        def tap_gate(match):
            return match[0]+f" if(write(1,m+{int(match[1])},4)!=4){{bad(err);return;}}"
        body,count=re.subn(rf"^    {gate}\(m\+\d+,m\+(\d+),err\);$",tap_gate,body,flags=re.M)
        require(count==layers,"unexpected shared gate count")
    return 'extern "C" long write(int,const void*,unsigned long);\n'+body


def review(pkg,ref,vm=None):
    meta=metadata(pkg)
    with np.load(ref,allow_pickle=False) as r:
        require(meta["source"]==json.loads(r["source"].item()),"different guest source")
        ids,idx,score,probs,last,expected=(r[key] for key in ("ids","index","scores","probs","last","generated"))
        gates=r["gates"] if "gates" in r else np.empty((len(ids),0))
    n,layers,e=probs.shape
    require(gates.shape in ((n,0),(n,layers)) and np.isfinite(gates).all(),"gate oracle shape")
    shared=bool(gates.size)
    k=idx.shape[-1]
    require(1<=k<=min(e,8) and 1<=layers<=256 and n==len(ids)<=meta["capacity"] and
            score.shape==idx.shape==(n,layers,k) and all(np.isfinite(a).all() for a in (score,probs,last)),
            "route oracle shapes")
    require(ids.shape==(n,) and 7<=n and last.shape==(meta["vocab"],) and expected.shape==(8,)
            and np.issubdtype(ids.dtype,np.integer) and ((0<=ids)&(ids<meta["vocab"])).all(),
            "route oracle input")
    abi=request_abi(meta)
    req=abi.pack(n,1,0xffffffff,0,0,*ids,*([0]*(abi.size//4-5-n)))
    env=dict(os.environ,AIOS_THREADS="4")
    index=json.loads((pkg/"aios.json").read_text())
    require(index["kind"]=="linux" and index["isa"] in ("avx2","sse2"),"Linux package required")
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        for name in ("layout.h","guest.json"):
            shutil.copyfile(pkg/name,work/name)
        code=instrument((pkg/"program.inc").read_text(),layers,e,k,shared)
        (work/"program.inc").write_text(code)
        subprocess.run([BM/"native.sh",work,work/"native",index["isa"]],check=True,timeout=180)
        raw=subprocess.check_output([work/"native/host",pkg/"data.bin"],input=req,env=env,timeout=180)
    width=k*2+int(shared)
    offset=n*layers*width*4
    require(len(raw)==offset+abi.size+4*meta["vocab"] and abi.unpack_from(raw,offset)[3:5]==(1,0),
            "unexpected trace extent")
    tapped=np.frombuffer(raw,dtype="<f4",count=offset//4).reshape(n,layers,width)
    require(np.isfinite(tapped).all(),"non-finite trace")
    routes=tapped[:,:,:2*k].reshape(n,layers,k,2)
    row=np.frombuffer(raw,dtype="<f4",offset=offset+abi.size)
    original=response(pkg,ids.tolist(),meta["vocab"])
    require(original.tobytes()==row.tobytes(),"instrumentation changed final scores")
    diff=abs(row.astype(np.float64)-last)
    cmd=[sys.executable,"-S",ROOT/"aios","run",pkg,"--ids",",".join(map(str,ids[:7])),
         "--tokens",str(len(expected))]
    actual=json.loads(subprocess.check_output(cmd,env=env,timeout=180))
    gap=np.sort(probs,axis=-1)
    report=dict(positions=n,layers=layers,experts=e,k=k,decisions=n*layers,
        ordered_matches=int((routes[...,0]==idx).all(-1).sum()),
        set_matches=int((np.sort(routes[...,0],axis=-1)==np.sort(idx,axis=-1)).all(-1).sum()),
        selected_weight_peak=float(abs(routes[...,1]-score).max()),
        minimum_selection_gap=float((gap[...,-k]-gap[...,-k-1]).min()) if k<e else None,
        unvisited_by_layer=[sorted(set(range(e))-set(v.ravel().tolist()))
                            for v in routes[...,0].transpose(1,0,2)],
        row_peak=float(diff.max()),row_rms=float(np.sqrt(np.mean(diff**2))),bit_exact_probe=True,
        generated=actual,expected=expected.tolist())
    report["selected_mass_range"]=[float(f(score.sum(-1))) for f in (np.min,np.max)]
    if shared:
        report["shared_gate_peak"]=float(abs(tapped[:,:,-1]-gates).max())
        report["shared_gate_range"]=[float(gates.min()),float(gates.max())]
        require(report["shared_gate_peak"]<=1e-4,"shared gate mismatch")
    if vm:
        guest=metadata(vm)
        require(all(guest[key]==meta[key] for key in ("source","program","files")),
                "different VM source, code or data")
        prompts=(json.dumps(ids[:7].tolist())+"\n")*2
        cmd=[sys.executable,"-S",ROOT/"aios","session",vm,"--accel","kvm","--cores","4",
             "--tokens",str(len(expected)),"--raw-ids"]
        rows=subprocess.check_output(cmd,input=prompts,text=True,timeout=240)
        report["kvm_replay"]=[json.loads(line) for line in rows.splitlines()]==[expected.tolist()]*2
        require(report["kvm_replay"],"KVM generation mismatch")
    print(json.dumps(report),flush=True)
    require(report["ordered_matches"]==n*layers and report["selected_weight_peak"]<=1e-4,"route mismatch")
    require(report["row_peak"]<=.01 and report["row_rms"]<=.001 and row.argmax()==last.argmax(),
            "terminal score mismatch")
    require(actual==expected.tolist(),"generated trajectory mismatch")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    commands=cli.add_subparsers(dest="mode",required=True)
    make=commands.add_parser("fixture")
    make.add_argument("output",type=Path)
    make.add_argument("--shared",action="store_true")
    ref=commands.add_parser("oracle")
    ref.add_argument("source",type=Path)
    ref.add_argument("prefix",type=Path)
    ref.add_argument("output",type=Path)
    ref.add_argument("--ablate",action="store_true",help="compare shared-expert controls offline")
    audit=commands.add_parser("storage")
    audit.add_argument("source",type=Path)
    audit.add_argument("pkg",type=Path)
    test=commands.add_parser("review")
    test.add_argument("pkg",type=Path)
    test.add_argument("reference",type=Path)
    test.add_argument("--vm",type=Path)
    args=cli.parse_args()
    if args.mode=="fixture":
        fixture(args.output,args.shared)
    elif args.mode=="storage":
        storage(args.source,args.pkg)
    elif args.mode=="oracle":
        oracle(args.source,args.prefix,args.output,args.ablate)
    else:
        review(args.pkg,args.reference,args.vm)
