"""E453. Offline acceptance for a tiled causal image and a fixed raw-ID test."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from capture import load
from ir import check
from test_window import prompt,record,SOURCE


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def execute(root,mode,payload):
    p=subprocess.run([(root/"window").resolve(),mode],input=payload,capture_output=True,
                     env=dict(os.environ,AIOS_REPORT_TILES="1"),cwd="/",timeout=300)
    print(mode,p.stderr.decode()[:500].strip())
    check(p.returncode==0,"window failed")
    return p.stdout


def compare(rows,truth):
    check(rows.shape==truth.shape and np.isfinite(rows).all() and np.isfinite(truth).all(),"nonfinite or shape")
    delta=rows.astype(np.float64)-truth
    rel=np.linalg.norm(delta,axis=-1)/np.maximum(np.linalg.norm(truth,axis=-1),1e-12)
    return float(np.abs(delta).max()),float(rel.max()),float(np.linalg.norm(delta)/max(np.linalg.norm(truth),1e-12))


def generation(line,n,expected):
    fields=line.split()
    check(list(map(int,fields[:2]))==[n,len(expected)] and list(map(int,fields[7:]))==expected,"reply mismatch")
    return int(fields[2])


@torch.no_grad()
def verify(source,root,tokens,count):
    m=json.loads((root/"manifest.json").read_text())
    b=m["binding"]
    n=len(tokens)
    check(0<n<=32768 and 1<=count<=64 and n+count-1<=b["capacity"],"fixture limits")
    check(digest(root/"window")==b["worker"] and digest(root/"data.bin")==m["weights_sha256"],"executable or data changed")
    archives=b["archives"].copy()
    for prefix,part in (("op",m),("prefill",m["prefill"]),("short",b.get("short",{}))):
        archives.update({prefix+str(i):sha for i,sha in enumerate(part.get("archives",[]))})
    check({p.stem:digest(p) for p in root.glob("*.archive")}==archives,"archive set")
    for name in archives:
        check((root/(name+".metallib")).read_bytes() in (root/(name+".archive")).read_bytes(),"library/archive mismatch")
    check(set(archives)=={p.stem for p in root.glob("*.metallib")},"libraries")
    print("image",b["worker"],"weights",m["weights_sha256"],"archives",len(archives))
    wire=record(tokens,count)
    vocab=m["outputs"][0]["shape"][-1]
    raw=execute(root,"scores",wire)
    logits=np.frombuffer(raw,"<f4").reshape(count,vocab)
    ids=logits.argmax(1).tolist()
    print("prompt",n,"fixture",hashlib.sha256(wire).hexdigest(),"scores",hashlib.sha256(raw).hexdigest(),"ids",ids)
    torch.set_num_threads(6)
    model=load(source,"auto")
    # Teacher force the observed trajectory. Require every source argmax to
    # choose that trajectory, including the first and last positions.
    seq=tokens+ids[:-1]
    print("full FP32 source",len(seq),"positions",flush=True)
    full=model(input_ids=torch.tensor([seq]),use_cache=True,logits_to_keep=count)
    truth=full.logits[0].numpy()
    scores=compare(logits,truth)
    greedy=np.array_equal(logits.argmax(1),truth.argmax(1))
    print("logits absolute, worst row relative L2, aggregate relative L2",scores,"greedy",greedy)
    cache=full.past_key_values.to_legacy_cache()
    check(len(cache)==len(b["links"])==b["states"]//2,"cache arity")
    bank=[None]*b["states"]
    for indices,layer in zip(b["links"],cache,strict=True):
        for index,tensor in zip(indices,layer,strict=True):
            check(bank[index] is None,"duplicate cache link")
            bank[index]=tensor[0].numpy()
    state=execute(root,"state",wire)
    stored=np.frombuffer(state,"<f4").reshape(b["states"],b["kv"],len(seq),b["dim"])
    per=[compare(a,r) for a,r in zip(stored,bank,strict=True)]
    worst=np.max(per,axis=0).tolist()
    print("KV bytes",len(state),hashlib.sha256(state).hexdigest(),"peak absolute, head-row relative, tensor relative",worst)
    print("strict absolute 1e-4",max(scores[0],worst[0])<=1e-4)
    # Keep the test_binding.py criterion on every logit row and KV
    # tensor. Report worst head-row and absolute error separately.
    check(greedy and scores[1]<1e-4 and worst[2]<1e-4,"window relative contract failed")
    short=tokens[-5:]
    lines=execute(root,"generate",wire+record(short,3)+wire).splitlines()
    check(len(lines)==3,"reset count")
    for line in (lines[0],lines[2]):
        print("submissions",generation(line,n,ids))
    check(lines[1].split()[7:]==execute(root,"generate",record(short,3)).split()[7:],"short isolation")
    for stop in sorted({ids[0],ids[count//2],ids[-1]}):
        payload=wire[:8]+struct.pack("<I",stop)+wire[8:]
        generation(execute(root,"eos",payload),n,ids[:ids.index(stop)+1])
    for wire_bad in (struct.pack("<II",32769,1),record([1],65),record([vocab],1),wire[:-1]):
        p=subprocess.run([root/"window","generate"],input=wire_bad,capture_output=True,timeout=30)
        check(p.returncode==1 and not p.stdout,"invalid request accepted")
    print("PASS full source decision and relative logit/KV checks, reset, EOS and bounds")
    return dict(prompt=n,outputs=count,ids=ids,scores=scores,cache=worst,request_sha256=hashlib.sha256(wire).hexdigest(),
                score_sha256=hashlib.sha256(raw).hexdigest(),cache_sha256=hashlib.sha256(state).hexdigest())


def publish(root,destination):
    check(not destination.exists() and not destination.is_symlink(),"destination exists")
    stamps={}
    for line in Path(__file__).with_name("SHA256SUMS").read_text().splitlines():
        sha,path=line.split()
        if Path(path).parent==SOURCE:
            check(digest(Path(path))==sha,"source drift")
            stamps[Path(path).name]=sha
    check({"model.safetensors","tokenizer.json","config.json"}<=stamps.keys(),"checkpoint manifest")
    print("checkpoint",stamps)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage=Path(tmp)/"image"
        stage.mkdir()
        for p in root.iterdir():
            if p.name in ("manifest.json","data.bin","window") or p.suffix in (".archive",".metallib"):
                os.link(p,stage/p.name)
        result=verify(SOURCE,stage,prompt(4096),32)
        report=dict(source=stamps,contract="window-relative",verified=result,
                    files={p.name:digest(p) for p in stage.iterdir()})
        (stage/"acceptance.json").write_text(json.dumps(report,indent=2)+"\n")
        stage.rename(destination)
    print("published",destination)


if __name__=="__main__":
    publish(Path(sys.argv[1]),Path(sys.argv[2]))
