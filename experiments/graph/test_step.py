"""Full-prefix oracle for a native cached one-token program."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import numpy as np
import torch

from compiler import export
from ir import check
from test_graph import CASES,examples

CAP=8


def record(stream,reset,token):
    return struct.pack("<IIq",stream,reset,token)


@torch.no_grad()
def oracle(model,prompt,n):
    tokens=[]
    answers=[]
    for j in range(n):
        tokens.append(prompt[j] if j<len(prompt) else int(answers[-1].argmax()))
        out=model(input_ids=torch.tensor([tokens]),use_cache=False)
        check(out.past_key_values is None,"oracle used cache")
        answers.append(out.logits[0,-1].numpy().copy())
    return answers


def check_model(name,local=None):
    source,task=CASES[name] if local is None else (local,"auto")
    for row in Path(__file__).with_name("SHA256SUMS").read_text().splitlines():
        digest,file=row.split()
        if Path(file)==source or Path(file).parent==source:
            with open(file,"rb") as f:
                check(hashlib.file_digest(f,"sha256").hexdigest()==digest,"fixture "+file)
            print(digest,file)
    if local is None:
        prompts=[s["input_ids"][0].tolist() for s in examples(name)]
    else:
        from tokenizers import Tokenizer
        for file in ("config.json","model.safetensors","tokenizer.json"):
            with (source/file).open("rb") as f:
                print(hashlib.file_digest(f,"sha256").hexdigest(),file)
        tokenizer=Tokenizer.from_file(str(source/"tokenizer.json"))
        prompts=[tokenizer.encode("The capital of "+country+" is",add_special_tokens=False).ids
                 for country in ("France","Japan")]
        check(prompts[0]!=prompts[1] and all(0<len(p)<7 for p in prompts),"step prompts")
    if name=="quantized":
        prompts[1]=prompts[1][:3]
    root=Path(tempfile.mkdtemp(prefix="step-"+name+"-",dir="build/capture"))/"image"
    print("deployment",root)
    graph,model=export(source,dict(input_ids=np.array([[prompts[0][0]]],dtype="int64")),
                       task,root,context=CAP,archive=local is not None)
    meta=json.loads((root/"manifest.json").read_text())
    pairs=meta["step"]["state"]
    check(len(pairs)==2*model.config.num_hidden_layers,"cache pair count")
    plan=json.loads((root/"memory.json").read_text())
    cursor=plan["state_base"]
    for pair in pairs:
        old,new=[plan["slots"][pair[k]] for k in ("input_slot","output_slot")]
        check(old==new and old["offset"]==cursor and old["persistent"],"state placement")
        cursor+=(old["bytes"]+255)//256*256
    check(cursor+plan["state_stride"]==plan["arena_bytes"] and
          plan["state_base"]==plan["constant_bytes"]+plan["mutable_bytes"],"state boundary")
    check((root/"sample.bin").read_bytes()==record(0,1,prompts[0][0]),"input ABI")
    print("persistent tensors",len(pairs),"state bytes",plan["state_bytes"])
    answers=[oracle(model,p,n) for p,n in zip(prompts,[7,CAP])]
    vocab=answers[0][0].size
    for p,rows in zip(prompts,answers):
        print("prompt",p,"greedy",[int(row.argmax()) for row in rows[len(p)-1:]])
    if name=="decoder":
        from tokenizers import Tokenizer
        t=Tokenizer.from_file("models/qwen3/tokenizer.json")
        print("continuations",[t.decode([int(x.argmax()) for x in y[4:]]) for y in answers])
    # First finish A and reset it while B still has two pending steps.
    # Replay A on both streams to catch stale state or shared feedback.
    order=[(s,s,j) for j in range(6) for s in (0,1)]
    order+=[(0,0,6),(0,0,0),(1,1,6),(0,0,1),(1,1,7)]
    order+=[(0,0,j) for j in range(2,7)]+[(1,0,j) for j in range(7)]
    def item(stream,case,j):
        p=prompts[case]
        return record(stream,int(j==0),p[j] if j<len(p) else -1)
    payload=b"".join(item(*k) for k in order)
    binary=(root/"run").resolve()
    libs=subprocess.check_output(["otool","-L",binary],text=True)
    check(not any(s in libs.lower() for s in ("libtorch","libpython","onnxruntime","coreml","mlx.","accelerate.framework")),"runtime dependency")
    print("native libraries",[Path(s.split(" (")[0]).name for s in libs.splitlines()[1:]])
    for mode in ("cpu","gpu"):
        proc=subprocess.run([binary,mode],input=payload,capture_output=True,cwd="/",timeout=600)
        print(proc.stderr.decode()[:1000].strip())
        count=len(order) if mode=="gpu" else 0
        check(proc.returncode==0 and len(proc.stdout)==len(order)*vocab*4 and
              f"jobs={len(order)} submissions={count} waits={count}".encode() in proc.stderr,"native execution")
        observed=np.frombuffer(proc.stdout,dtype="<f4").reshape(len(order),vocab)
        seen={}
        worst=peak=0
        for (stream,case,j),got in zip(order,observed):
            ref=answers[case][j]
            diff=got-ref
            rel=float(np.linalg.norm(diff)/np.linalg.norm(ref))
            err=float(np.abs(diff).max())
            check(rel<1e-4 and got.argmax()==ref.argmax(),
                  f"{mode} stream={stream} case={case} pos={j} L2={rel} max={err} ids={got.argmax()}/{ref.argmax()}")
            worst=max(worst,rel)
            peak=max(peak,err)
            check(seen.setdefault((case,j),got.tobytes())==got.tobytes(),"state contamination")
        print(mode,"steps",len(order),"prefixes",len(seen),"values",observed.size,
              "max_relative_l2",worst,"max_abs",peak,"replays",len(order)-len(seen),
              "digest",hashlib.sha256(proc.stdout).hexdigest())
        if name=="quantized":
            rejections(binary,mode,vocab)
    print("PASS",name,"cached steps vs uncached source, argmax, interleaving, reset, cross-stream replay")


def rejections(binary,mode,vocab):
    start=record(0,1,1)
    more=record(0,0,-1)
    for data,n,error in [
            (start[:-1],0,"incomplete step"),(record(2,1,0),0,"invalid stream"),
            (record(0,2,0),0,"reset flag"),(more,0,"reset required"),
            (start+record(1,0,1),1,"reset required"),
            (start+record(0,1,-1),1,"invalid token"),
            (record(0,1,-2),0,"invalid token"),(record(0,1,vocab),0,"index outside"),
            (start+more*CAP, CAP,"context limit"),(start*65,64,"request limit")]:
        proc=subprocess.run([binary,mode],input=data,capture_output=True,timeout=120)
        check(proc.returncode==1 and error.encode() in proc.stderr and len(proc.stdout)==n*vocab*4,
              f"failed rejection {mode} {error} {proc.stderr[:300]}")
    print("PASS",mode,"10 invalid requests and limits")


if __name__=="__main__":
    if sys.argv[1]=="--local":
        check_model("local",Path(sys.argv[2]))
    else:
        check_model(sys.argv[1])
