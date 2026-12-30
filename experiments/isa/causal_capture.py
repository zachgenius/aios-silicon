"""Capture the original checkpoint and locate a residual block boundary in graph order."""
from pathlib import Path
import tempfile
import json
import numpy as np
from backend import verify_source,check,GRAPH
from compiler import import_graph
from step import prompt_graph
from emit import build
from optimize import fuse
from indexed import lower
from window_plan import emit
import torch

SOURCE=Path("models/qwen3")
BASE=Path("build/capture/e125")
CURRENT=Path("build/isa/decoder")


@torch.no_grad()
def capture():
    for name in ("config.json","model.safetensors","tokenizer.json"):
        verify_source(SOURCE/name)
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="decoder-"))/"image"
    print("destination",root)
    seed=np.array([[1]],dtype=np.int64)
    width=256
    raw,model=import_graph(SOURCE,{"input_ids":seed},"auto",width,window=True)
    cfg=model.config
    check(cfg.max_position_embeddings>=32768 and not getattr(cfg,"sliding_window",None)
          and not getattr(cfg,"rope_scaling",None),"dense window")
    prompt=prompt_graph(model,dict(input_ids=torch.from_numpy(seed)),width,width,window=True)
    build(raw,root,SOURCE,context=width,opt="indexed",prompt=prompt,window=True)
    emit(root,raw,prompt,cfg.max_position_embeddings)
    for f in ("graph.inc","prefill.inc","window.inc","manifest.json"):
        print("against E125",f,(BASE/f).read_bytes()==(root/f).read_bytes())
    check(json.loads((root/"manifest.json").read_text())["weights_sha256"]==
          json.loads((BASE/"manifest.json").read_text())["weights_sha256"],"weights")
    g=lower(fuse(raw),window=True)
    calls=[]
    for i,(op,args,out,_) in enumerate(g.calls):
        calls.append([op,[x.slot for x in args],out.slot,out.shape])
        if i<34:print(i,*calls[-1])
    (root/"step.json").write_text(json.dumps(calls))
    print("PASS captured",len(calls),"calls with matched weight layout")
    CURRENT.write_text(str(root)+"\n")


if __name__=="__main__":
    capture()
