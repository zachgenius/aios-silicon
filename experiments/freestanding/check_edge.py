"""Fill the output tape and evaluate position 511 on the same request."""
from pathlib import Path
import sys
import numpy as np
import torch

from build import check
from survey import sources
from capture import load
from run_typed import Image


@torch.no_grad()
def boundary(source,root):
    image=Image(root)
    check(sources(source)==image.source and image.capacity==512,"source and capacity")
    print("image",image.digest)
    context="".join(f"Record {j}: {j*5%37} red, {j*2%13} blue.\n" for j in range(80))
    suffix=image.encode("\nThe capital of France is")
    prompt=image.encode(context)[:449-len(suffix)]+suffix
    check(len(prompt)==449,"prompt")
    out,raw=image.request(prompt,64)
    check(len(out)==64,"fill tape")
    model=load(source,"causal-lm")
    seq=torch.tensor([prompt+out[:-1]],dtype=torch.long)
    check(seq.shape==(1,512),"full context")
    rows=model(input_ids=seq,use_cache=False).logits[0,-64:].float().numpy()
    last=np.frombuffer(raw,dtype="<f4")
    check(np.isfinite(rows).all() and np.isfinite(last).all(),"finite scores")
    wanted=rows.argmax(axis=1)
    matches=int((wanted==out).sum())
    delta=last.astype(float)-rows[-1].astype(float)
    peak=float(abs(delta).max())
    rms=float(np.sqrt(np.mean(delta**2)))
    print("guest",out)
    print("source",wanted.tolist())
    print("edge",source,"positions",seq.shape[-1],"matches",matches,"max_abs",peak,"rms",rms)
    check(matches==64 and last.argmax()==out[-1] and peak<0.05 and rms<0.01,"edge drift")


if __name__=="__main__":
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    for source in (Path("models/graphs/pythia70m"),Path("models/graphs/smollm2"),Path("models/qwen3")):
        boundary(source,root/source.name)
    print("PASS three guests at 512 evaluated positions and 64 greedy outputs")
