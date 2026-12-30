"""Differential checks for a bounded dense-cache image before publication."""
import hashlib
import json
import struct
import subprocess
import numpy as np
import torch
from emit import compile_host
from ir import check
from step import prepare


def prepare_steps(model,samples,context):
    check(len(samples)==2,"step verification needs two prompts")
    for case in samples:
        check(set(case)=={"input_ids"},"step verification requires token IDs")
        ids=case["input_ids"]
        check(ids.dtype==torch.int64 and ids.ndim==2 and ids.shape[0]==1
              and 1<=ids.shape[1]<context,"leave room for feedback")
    check(not torch.equal(samples[0]["input_ids"],samples[1]["input_ids"]),"duplicate prompts")
    check(2*sum(case["input_ids"].shape[1]+1 for case in samples)<=64,"step verification request limit")
    return prepare(model,{"input_ids":samples[0]["input_ids"][:,:1]},context)


def references(model,samples,limit=None):
    refs=[]
    full=[]
    for case in samples:
        prompt=case["input_ids"][0].tolist()
        prefix=[]
        rows=[]
        for j in range(limit or len(prompt)+1):
            prefix.append(prompt[j] if j<len(prompt) else int(rows[-1][0].argmax()))
            ids=torch.tensor([prefix])
            # Neither call receives a cache. Recompute every prefix from scratch.
            plain=model(input_ids=ids,use_cache=False)
            check(plain.past_key_values is None,"unexpected oracle state")
            state=model(input_ids=ids,use_cache=True).past_key_values.to_legacy_cache()
            rows.append((plain.logits[0,-1].numpy().copy(),
                         [v.numpy().copy() for pair in state for v in pair]))
        refs.append(rows)
        # Diagnostic only. A full causal pass uses one matrix shape for all
        # positions. Compare it to every shorter pass and to native replay.
        final_scores=plain.logits[0].numpy().copy()
        final_bank=rows[-1][1]
        full.append([(final_scores[j],[v[:,:,:j+1] for v in final_bank]) for j in range(len(rows))])
        print("source only, short vs full, logits/cache max_abs by position",
              [(errors(a,c)[0],max(errors(v,w)[0] for v,w in zip(b,d,strict=True)))
               for (a,b),(c,d) in zip(rows,full[-1],strict=True)])
    return refs,full


def check_history(current,previous,pos):
    """Compare the raw FP32 bits, including signed zeros, before taking a new snapshot."""
    check(len(current)>0 and (pos==0 or len(current)==len(previous)),"history count")
    for i,a in enumerate(current):
        check(a.ndim==4 and a.shape[2]==pos+1 and a.dtype==np.float32,"append extent")
        if pos:
            old=previous[i]
            head=a[:,:,:pos]
            check(old.shape==head.shape and old.tobytes()==head.tobytes(),
                  f"history changed before position {pos} in tensor {i}")


def incremental(model,samples,refs):
    """Use the installed model's returned cache directly, without the compiler adapter."""
    result=[]
    for case,(sample,oracle) in enumerate(zip(samples,refs,strict=True)):
        tokens=sample["input_ids"][0].tolist()
        past=None
        previous=[]
        rows=[]
        for pos,(scores,_) in enumerate(oracle):
            token=tokens[pos] if pos<len(tokens) else int(rows[-1][0].argmax())
            out=model(input_ids=torch.tensor([[token]]),past_key_values=past,use_cache=True)
            past=out.past_key_values
            if not pos:
                print("source cache",case,type(past).__module__,type(past).__name__)
            pairs=past.to_legacy_cache()
            check(all(len(pair)==2 for pair in pairs),"expected key and value")
            bank=[v.numpy().copy() for pair in pairs for v in pair]
            check_history(bank,previous,pos)
            logits=out.logits[0,-1].numpy().copy()
            check(logits.argmax()==scores.argmax(),"incremental source decision differs from uncached")
            rows.append((logits,[a[:,:,pos:pos+1].copy() for a in bank]))
            previous=bank
        result.append(rows)
    return result


def new_rows(raw,layout,pos,previous):
    arrays=[np.frombuffer(raw,"<f4",count=int(np.prod(shape)),offset=off)
            .reshape(shape)[:,:,:pos+1] for off,shape in layout]
    check_history(arrays,previous,pos)
    return arrays


def compare_writes(actual,expected,case,pos,first):
    peak=relative=0.
    for i,(got,ref) in enumerate(zip(actual,expected,strict=True)):
        err,rel=errors(got,ref)
        peak=max(peak,err)
        relative=max(relative,rel)
        if pos>0 and err:
            for event,match in (("difference",True),("limit",max(err,rel)>1e-4)):
                if match and event not in first:
                    idx=np.unravel_index(np.abs(got.astype(np.float64)-ref).argmax(),got.shape)
                    first[event]=dict(case=case,pos=pos,layer=i//2,kind="KV"[i%2],
                                      head=int(idx[1]),lane=int(idx[3]),native=float(got[idx]),
                                      source=float(ref[idx]),max_abs=err,relative_l2=rel)
    return peak,relative


def requests(samples,limit=None):
    prompts=[s["input_ids"][0].tolist() for s in samples]
    if limit is not None:
        check(max(map(len,prompts))<limit<=16,"step verification request limit")
    order=[(stream,case,j) for swap in (0,1)
           for j in range(limit or max(map(len,prompts))+1) for stream in (0,1)
           for case in (stream^swap,) if limit is not None or j<=len(prompts[case])]
    check(len(order)<=64,"step verification request limit")
    payload=b"".join(struct.pack("<IIq",s,int(j==0),prompts[c][j] if j<len(prompts[c]) else -1)
                     for s,c,j in order)
    return order,payload


def errors(got,ref):
    check(got.shape==ref.shape and got.dtype==ref.dtype==np.float32,"oracle type or extent")
    diff=got.astype(np.float64)-ref
    check(np.isfinite(diff).all(),"nonfinite state or score")
    return (float(np.abs(diff).max()),float(np.linalg.norm(diff)/max(np.linalg.norm(ref.astype(np.float64)),1e-12)))


def validate_bank(raw,layout,expected,pos):
    check(len(layout)==len(expected),"cache count")
    peak=relative=0.
    for (off,shape),ref in zip(layout,expected,strict=True):
        a=np.frombuffer(raw,"<f4",count=int(np.prod(shape)),offset=off).reshape(shape)
        check(not np.any(a[:,:,pos+1:]),"nonzero unused cache row")
        err,rel=errors(a[:,:,:pos+1],ref)
        peak=max(peak,err)
        relative=max(relative,rel)
    return peak,relative


def numeric_verdict(prefix,incremental):
    # Both schedules are mandatory finite diagnostics. Only a strict publication
    # requires simultaneous numerical agreement with a recomputed prefix.
    check(np.isfinite(prefix).all() and np.isfinite(incremental).all(),"nonfinite comparison")
    good=max(incremental)<=1e-4
    return {"strict":bool(good and max(prefix)<=1e-4),"incremental":bool(good)}


def verify_steps(root,model,samples,libs,*,fill_context=False,contract="strict"):
    check(contract in ("strict","incremental"),"cache contract")
    meta=json.loads((root/"manifest.json").read_text())
    plan=json.loads((root/"memory.json").read_text())
    stride=plan["state_stride"]
    layout=[]
    for pair,item in zip(meta["step"]["state"],meta["inputs"][3:],strict=True):
        old,new=(plan["slots"][pair[key]] for key in ("input_slot","output_slot"))
        off=old["offset"]-plan["state_base"]
        check(old==new and old["persistent"] and 0<=off and off+item["bytes"]<=stride,"cache placement")
        layout.append((off,item["shape"]))
    limit=meta["step"]["capacity"] if fill_context else None
    order,payload=requests(samples,limit)
    refs,full=references(model,samples,limit)
    steps=incremental(model,samples,refs)
    print("source incremental history exact, decisions match uncached")
    report_steps={}
    width=refs[0][0][0].nbytes
    check(width==meta["outputs"][0]["bytes"],"score width")
    print("cache tensors",len(layout),"bytes per stream",stride,"records",len(order))
    report=dict(libraries=libs,request_sha256=hashlib.sha256(payload).hexdigest(),
                records=len(order),context=meta["step"]["capacity"],state_tensors=len(layout))
    lengths=[s["input_ids"].shape[1] for s in samples]
    report["continuations"]=[[int(row[0].argmax()) for row in rows[length-1:]]
                             for rows,length in zip(steps,lengths,strict=True)]
    report["fill_context"]=fill_context
    print("prompt lengths",lengths,"greedy continuations",report["continuations"])
    debug=root/"audit"
    compile_host(root,audit=True)
    report.update(cache_contract=contract,verdicts={},full_width={},score_sha256={})
    for device in ("cpu","gpu"):
        def run(binary,span):
            p=subprocess.run([binary.resolve(),device],input=payload,cwd="/",capture_output=True,timeout=600)
            print(device,binary.name,p.stderr.decode()[:500].strip())
            n=len(order) if device=="gpu" else 0
            check(p.returncode==0 and len(p.stdout)==len(order)*span and
                  f"jobs={len(order)} submissions={n} waits={n}".encode() in p.stderr,"step execution")
            return p.stdout
        observed=run(debug,width+stride)
        deployed=run(root/"run",width)
        report["score_sha256"][device]=hashlib.sha256(deployed).hexdigest()
        if fill_context:
            # Isolate the original stream 0 run and append one extra feedback request.
            indices=[i for i,item in enumerate(order) if item[:2]==(0,0)]
            check(len(indices)==limit,"incomplete stream")
            extra=b"".join(payload[i*16:i*16+16] for i in indices)+struct.pack("<IIq",0,0,-1)
            p=subprocess.run([(root/"run").resolve(),device],input=extra,cwd="/",capture_output=True,timeout=600)
            check(p.returncode==1 and p.stderr.splitlines()[-1:]==[b"context limit"] and
                  p.stdout==b"".join(deployed[i*width:(i+1)*width] for i in indices),
                  "overflow rejection or isolated scores")
            print(device,"isolated replay exact",limit,"overflow rejected without extra output")
        seen={}
        maxima=np.zeros(4)
        diagnostic=np.zeros(4)
        by_position={}
        previous=[[],[]]
        first={key:{} for key in ("incremental","short","full")}
        writes={}
        history_rows=0
        for i,(stream,case,pos) in enumerate(order):
            blob=observed[i*(width+stride):(i+1)*(width+stride)]
            check(blob[:width]==deployed[i*width:(i+1)*width],"audit changes logits")
            check(seen.setdefault((case,pos),blob)==blob,"cross-stream replay drift")
            logits,bank=refs[case][pos]
            scores=np.frombuffer(blob[:width],"<f4")
            check(logits.argmax()==scores.argmax(),"feedback decision drift")
            live=new_rows(blob[width:],layout,pos,previous[stream])
            previous[stream]=live
            history_rows+=pos*len(live)
            actual=[v[:,:,pos:pos+1] for v in live]
            step_logits,appended=steps[case][pos]
            check(scores.argmax()==step_logits.argmax(),"incremental decision drift")
            step=(*errors(scores,step_logits),
                  *compare_writes(actual,appended,case,pos,first["incremental"]))
            writes[pos]=np.maximum(writes.get(pos,np.zeros(4)),step)
            for key,control in (("short",bank),("full",full[case][pos][1])):
                compare_writes(actual,[a[:,:,pos:pos+1] for a in control],case,pos,first[key])
            row=(*errors(scores,logits),*validate_bank(blob[width:],layout,bank,pos))
            maxima=np.maximum(maxima,row)
            target,bank=full[case][pos]
            other=(*errors(scores,target),*validate_bank(blob[width:],layout,bank,pos))
            diagnostic=np.maximum(diagnostic,other)
            by_position[pos]=np.maximum(by_position.get(pos,np.zeros(4)),
                                        (row[0],row[2],other[0],other[2]))
        metrics=dict(zip(("logits_abs","logits_rel","cache_abs","cache_rel"),maxima.tolist()))
        print(device,"max abs by position [short logits, cache, full logits, cache]",
              {k:v.tolist() for k,v in by_position.items()})
        report["full_width"][device]=dict(zip(metrics,diagnostic.tolist()))
        print(device,"full width diagnostic only",report["full_width"][device])
        per_step=np.max(list(writes.values()),axis=0)
        report_steps[device]=dict(maxima=dict(zip(metrics,per_step.tolist())),first=first,
                                  history_rows=history_rows,appends=len(layout)*len(order))
        print(device,"incremental by position [logits abs/rel, new cache row abs/rel]",
              {k:v.tolist() for k,v in writes.items()})
        print(device,"first differences after position 0",first)
        print(device,"incremental",report_steps[device]["maxima"],"appends",len(layout)*len(order),
              "old tensor rows exact",history_rows)
        report[device]=metrics
        print(device,metrics,"exact replays",len(order)-len(seen),"all greedy choices match")
        report["verdicts"][device]=numeric_verdict(maxima,per_step)
        print(device,"numerical verdicts",report["verdicts"][device],"selected",contract)
        if device=="gpu" and meta.get("autonomous"):
            from checked_replay import verify
            report["autonomous"]=verify(root,samples,report["continuations"],seen)
            if "prompt_prefix" in meta:
                report["pruned"]=verify(root,samples,report["continuations"],seen,mode="pruned",
                                        first_ids=[int(rows[0][0].argmax()) for rows in steps])
    report["incremental"]=report_steps
    debug.unlink()
    check(all(v[contract] for v in report["verdicts"].values()),"cached verification exceeded 1e-4")
    (root/"sample.bin").write_bytes(payload)
    return report
