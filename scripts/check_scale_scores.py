"""Offline adjudication of the 32-input comparison, outside the timing runs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from check_scale import PREFIX
from check_source_capture import metadata, require, response


def verify(source,pkg,peer,gguf):
    import torch
    from transformers import AutoModelForCausalLM
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"/"freestanding"))
    from survey import sources

    info = metadata(pkg)
    require(info["source"]==sources(source) and info["capacity"]==2048 and
            info["vocab"]>=30000,"source or profile")
    ids = PREFIX[:32]
    raw = subprocess.check_output([peer,gguf,"4","--scale-scores"],timeout=180)
    rows = {"peer":np.frombuffer(raw,dtype="<f4"),
            "aios":response(pkg,ids,info["vocab"])}
    torch.set_num_threads(3)
    model = AutoModelForCausalLM.from_pretrained(str(source),local_files_only=True,
        trust_remote_code=False,dtype=torch.float32,attn_implementation="eager",use_safetensors=True).eval()
    with torch.no_grad():
        rows["fp32"] = model(torch.tensor([ids]),use_cache=False).logits[0,-1].numpy()
    require(all(v.shape==(info["vocab"],) and np.isfinite(v).all() for v in rows.values()),
            "unexpected score row")
    result = {}
    for label,scores in rows.items():
        order = np.argsort(-scores,kind="stable")[:3]
        delta = scores.astype(np.float64)-rows["fp32"]
        result[label] = dict(ids=order.tolist(),logits=scores[order].tolist(),
                             peak=float(abs(delta).max()),rms=float(np.sqrt(np.mean(delta**2))))
    print(json.dumps(result),flush=True)
    require(result["aios"]["ids"][0]==result["fp32"]["ids"][0] and
            result["aios"]["peak"]<=0.01 and result["aios"]["rms"]<=0.001,"logit regression")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("source","linux","peer","gguf"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    verify(a.source,a.linux,a.peer,a.gguf)
