"""Cross-check every greedy choice with causal source logits and the terminal score row."""
from pathlib import Path
import sys
import numpy as np
import torch

from build import check
from survey import sources
from capture import load
from generate_guest import run,verify_guest
from run_typed import Image

CASES=[("The capital of Italy is",6),("One day",4),("2 + 2 =",3),("Rain",8),
       ("Count the days of the week. "*4,4),("def add(a, b):\n    return",7),
       ("Sydney is in",5),("日本の首都は",5)]


@torch.no_grad()
def validate(source,root,prior):
    image=Image(root)
    print("image",image.digest,"vocab",image.vocab)
    check(sources(source)==image.source,"different checkpoint")
    model=load(source,"causal-lm")
    check(model.config.vocab_size==image.vocab,"source vocabulary")
    if prior:
        previous,compiler=prior
        verify_guest(previous,compiler)
    for ids,count,status in [([],1,1),([image.vocab],1,2),([1]*image.capacity,2,1),([1],65,1)]:
        run(root,root,ids,count,status=status,vocab=image.vocab)
    first=None
    worst=error=total=0
    failed=[]
    for j,(text,count) in enumerate(CASES):
        ids=image.encode(text)
        out,raw=image.request(ids,count)
        # All positions in a single unpadded causal forward. If every argmax
        # matches, induction gives the source's free-running greedy trajectory.
        tokens=torch.tensor([ids+out[:-1]],dtype=torch.long)
        ref=model(input_ids=tokens,use_cache=False).logits[0,-count:].float().numpy()
        expected=ref.argmax(axis=-1).tolist()
        actual=np.frombuffer(raw,dtype="<f4")
        check(np.isfinite(ref).all() and np.isfinite(actual).all() and
              actual.argmax()==out[-1],"finite and consistent vocabulary")
        delta=actual.astype(float)-ref[-1].astype(float)
        peak=float(np.max(abs(delta)))
        rms=float(np.sqrt(np.mean(delta**2)))
        same=None
        if prior:
            same=run(previous,compiler,ids,count)==(out,raw)
        print("case",j,"length",len(ids),"guest",out,"source",expected,
              "max_abs",peak,"rms",rms,"E538_bytes",same,flush=True)
        if peak>=0.05 or rms>=0.01 or expected!=out or same is False:
            failed.append(j)
        worst=max(worst,peak)
        error=max(error,rms)
        total+=len(out)
        if first is None:
            first=ids,out,raw
    ids,out,raw=first
    check(image.request(ids,len(out))==(out,raw),"request isolation")
    check(image.request(ids,len(out),out[0])[0]==out[:1],"EOS")
    print("review",source,"cases",len(CASES),"choices",total,"max_abs",worst,"max_rms",error,"failed",failed)
    check(not failed,"differential failure")
    print("PASS source IDs, terminal rows, invalid requests, replay and EOS")


if __name__=="__main__":
    torch.set_num_threads(2)
    root,previous,compiler=map(Path,sys.argv[1:])
    validate(Path("models/graphs/pythia70m"),root/"pythia70m",None)
    validate(Path("models/qwen3"),root/"qwen3",(previous,compiler))
    validate(Path("models/graphs/smollm2"),root/"smollm2",None)
