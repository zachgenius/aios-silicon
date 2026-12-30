"""Check the cut against the installed source forward at every input position."""
import os
from pathlib import Path
import subprocess
import numpy as np
from backend import verify_source,check
from probes import folder,digest
from test_window import record,prompt,SOURCE
from tokenizers import Tokenizer

ROOT=folder("decoder")
BASE=Path("build/capture/e125")


def env(name):
    return dict(os.environ,AIOS_TILE="square",AIOS_REDUCTION=name,AIOS_PREFILL_GROUP="1")


def invoke(name,mode,data):
    exe=(BASE if name=="e125" else ROOT)/"window"
    p=subprocess.run([exe,mode],input=data,env=env(name),capture_output=True,timeout=240)
    msg=p.stderr.decode()
    check(p.returncode==0,msg[-1200:])
    if name!="e125":
        check("policy="+name in msg and "Apple M3 Max" in msg,msg[:500])
    return p.stdout,msg


def source():
    import torch
    from capture import load
    for f in ("config.json","model.safetensors","tokenizer.json"):
        verify_source(SOURCE/f)
    torch.set_num_threads(4)
    return load(SOURCE,"auto")


def close(y,target):
    delta=y.astype("f8")-target
    rel=np.linalg.norm(delta,axis=-1)/np.maximum(np.linalg.norm(target,axis=-1),1e-10)
    print("max_abs",float(np.abs(delta).max()),"max relative L2",float(rel.max()))
    check(np.isfinite(rel).all() and rel.max()<1e-4,"source drift")


def test():
    binary=(ROOT/"window").read_bytes()
    check(b"kernel void " not in binary and b"newLibraryWithSource:" not in binary,"runtime source")
    print("strict executable",digest(binary))
    t=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    samples=[prompt(64),[42],t.encode("The capital of Italy is").ids,
             t.encode("Where does the river flow?").ids,prompt(64)]
    payload=b"".join(record(x,1) for x in samples)
    ref=None
    for key in ("compiler","native"):
        raw,msg=invoke(key,"block",payload)
        check(msg.count("submissions=1")==len(samples),"submission count")
        print(key,msg.strip(),digest(raw))
        check(ref is None or raw==ref,"archive mismatch")
        ref=raw
    import torch
    model=source()
    with torch.no_grad():
        want=np.concatenate([model(input_ids=torch.tensor([x]),use_cache=False,
                       output_hidden_states=True,logits_to_keep=1).hidden_states[1][0].numpy() for x in samples])
    y=np.frombuffer(ref,"<f4").reshape(want.shape)
    check(np.array_equal(y[:64],y[-64:]),"state leak")
    close(y,want)
    print("PASS first block",len(samples),"requests",y.shape,"all position checks, compiler bits, A/B/A")


if __name__=="__main__":
    test()
