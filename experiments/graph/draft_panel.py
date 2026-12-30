"""E366. Freeze causal draft states, predictions and independent full-vocabulary targets."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import torch
from tokenizers import Tokenizer

from draft_rules import FRESH,MODES
from hybrid_original import SOURCE,original
from hybrid_replay import check,run
from hybrid_validate import DISABLED,FAST
from lens_mtp import load_head,propose
from verify_check import image


def reference(scores,x,y,k,history):
    if not k:
        return scores.argmax(-1).tolist()
    best = scores[:,:k].argmax(-1).tolist()
    if history:
        for j,row in enumerate(scores):
            choices = sorted(set([best[j]]+x+y[:j+1]))
            best[j] = choices[int(row[choices].argmax())]
    return best


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    # Rebuilding the paired worker may change its binary hash. Only the
    # frozen trajectories and guesses are inputs to this offline stage.
    cases = json.loads((image(2)/"offers.json").read_bytes())["cases"]
    old = json.dumps(cases,sort_keys=True,separators=(",",":")).encode()
    check(sha256(old).hexdigest()=="ffb173248f44791cbdd804a6a472629c85e7eb4f6280d3a4495884c068b9bb73",
          "E363 offers changed")
    model = original()
    layer,rotary = load_head(model)
    head = model.get_output_embeddings()
    tok = Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    ids = [tok.encode(s,add_special_tokens=False).ids for _,s in FRESH]
    check(all(0<len(x)<=32 for x in ids),"position limit")
    targets = run([(x,33,64,DISABLED) for x in ids],FAST)
    cases += [dict(name=name,panel="held",ids=x,goal=y)
              for (name,_),x,(y,_,_) in zip(FRESH,ids,targets,strict=True)]
    check(len({tuple(c["ids"]) for c in cases})==len(cases)==24,"duplicate")
    root = Path(tempfile.mkdtemp(dir="build/capture",prefix="draft-")).resolve()
    # Compare the compiled head with the checkpoint by hashing its original BF16 bytes.
    weights = sha256()
    for chunk in head.weight.split(2048):
        weights.update(chunk.bfloat16().view(torch.uint16).numpy().tobytes())
    print("head",list(head.weight.shape),weights.hexdigest())
    vectors = []
    for c in cases:
        x,y = c["ids"],c["goal"]
        seq = x+y[:-1]
        tokens = torch.tensor([seq])
        r = model(input_ids=tokens,use_cache=False,output_hidden_states=True)
        check(len(y)==33 and r.logits.argmax(-1)[0,len(x)-1:].tolist()==y,"target "+c["name"])
        h = r.hidden_states[-1][:,:-1]
        n = h.shape[1]
        pos = torch.arange(n)[None,:]
        mask = torch.full((n,n),-torch.inf,dtype=h.dtype).triu(1)[None,None]
        output = layer(hidden_states=h,token_embeddings=model.get_input_embeddings()(tokens[:,1:]),
                       position_ids=pos,position_embeddings=rotary(h,pos),attention_mask=mask)
        hidden = output[0,len(x)-1:].contiguous()
        scores = head(hidden)
        check(hidden.shape[0]==32 and torch.isfinite(scores).all().item(),"draft shape or scores")
        c["picks"] = [reference(scores,x,y,*m) for m in MODES]
        if c["panel"]=="held":
            for j in (0,19):
                i = len(x)-1+j
                prefix = model(input_ids=tokens[:,:i+1],use_cache=False,output_hidden_states=True)
                check(int(prefix.logits[0,-1].argmax())==seq[i+1],"confirmed ID")
                pick = propose(model,layer,rotary,prefix.hidden_states[-1],seq[1:i+2],[i],steps=1)
                check(pick[0][0]==c["picks"][-1][j],"future leakage")
        else:
            check(c["picks"][-1]==c.pop("offers"),"E363 prediction drift")
        vectors.append(hidden.numpy().tobytes())
        print(c["panel"],c["name"],"prompt",x,"target",y,"matches",
              [sum(a==b for a,b in zip(row,y[1:],strict=True)) for row in c["picks"]])
    data = b"".join(vectors)
    (root/"states.bin").write_bytes(data)
    meta = dict(cases=cases,weights=weights.hexdigest(),shape=list(head.weight.shape),
                modes=MODES,states=sha256(data).hexdigest())
    raw = json.dumps(meta,separators=(",",":")).encode()
    (root/"panel.json").write_bytes(raw)
    Path("build/capture/draft-panel").write_text(str(root)+"\n")
    print("PASS 792 target IDs, 512 previous guesses, 16 isolated prefixes, panel",sha256(raw).hexdigest())


if __name__=="__main__":
    main()
