"""Measure incompatible absolute-error targets before compiling anything."""
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch
import transformers

from capture import load
from checked_holdout import digest
from checked_state import errors, incremental, references
from ir import check


def compare(rows,steps):
    """Only compare newly written values, once per coordinate, in FP64."""
    count=conflicts=score_conflicts=0
    first=worst=None
    score_peak=0.
    for pos,((logits,bank),(scores,written)) in enumerate(zip(rows,steps,strict=True)):
        score_peak=max(score_peak,errors(logits,scores)[0])
        score_conflicts+=int(np.count_nonzero(np.abs(logits.astype(np.float64)-scores)>2e-4))
        for i,(a,b) in enumerate(zip(bank,written,strict=True)):
            a=a[:,:,pos:pos+1]
            peak=errors(a,b)[0]
            delta=np.abs(a.astype(np.float64)-b)
            count+=delta.size
            conflicts+=int(np.count_nonzero(delta>2e-4))
            if worst is None or peak>worst["gap"]:
                idx=np.unravel_index(delta.argmax(),a.shape)
                worst=dict(pos=pos,layer=i//2,kind="KV"[i%2],head=int(idx[1]),lane=int(idx[3]),
                           prefix=float(a[idx]),incremental=float(b[idx]),gap=peak,lower_bound=peak/2)
                if first is None and peak>2e-4:
                    first=worst
    return dict(elements=count,conflicts=conflicts,first=first,worst=worst,
                score_conflicts=score_conflicts,score_peak=score_peak)


@torch.no_grad()
def main(source):
    torch.set_num_threads(2)
    extra=Path(__file__).with_name("transfer.txt")
    prompts=["The capital of France is","The capital of Japan is",*extra.read_text().splitlines()]
    tokenizer=Tokenizer.from_file(str(source/"tokenizer.json"))
    print("torch",torch.__version__,"transformers",transformers.__version__,"corpus",digest(extra))
    print("source",{p.name:digest(p) for p in sorted(source.iterdir())
                    if p.name in ("config.json","tokenizer.json") or p.suffix==".safetensors"})
    model=load(source,"auto")
    for text in prompts:
        ids=tokenizer.encode(text,add_special_tokens=False).ids
        check(len(ids)==5,"expected five tokens")
        samples=[dict(input_ids=torch.tensor([ids]))]
        refs,_=references(model,samples)
        steps=incremental(model,samples,refs)
        print("prompt",text,ids,"append comparison",compare(refs[0],steps[0]))
    print("source decisions agree and history exact for",len(prompts),"prompts")


if __name__=="__main__":
    main(Path(sys.argv[1]))
