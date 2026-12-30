"""E353. Freeze a held-out panel and compare uncached logits before any timing."""
from hashlib import sha256
import json

import torch
from tokenizers import Tokenizer

from hybrid_original import SOURCE,original
from hybrid_replay import run as baseline
from hybrid_validate import FAST
from verify_check import ROOT,EXE,DISABLED,audit,check,run

PROMPTS = [
    ("story","In the attic, Nora found a tiny brass key. She wondered"),
    ("explanation","Why does a metal spoon feel colder than a wooden one at room temperature?\n"),
    ("code","def unique_in_order(items):\n    \"\"\"Remove duplicates while preserving order.\"\"\"\n    "),
    ("chinese","雨停了，街边的小店又开门了。老板拿出"),
    ("list","Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday, Monday, Tuesday, Wednesday, Thursday,"),
    ("periodic"," red green blue red green blue red green blue red green blue red green blue"),
]


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    model = original()
    tok = Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    ids = [tok.encode(text,add_special_tokens=False).ids for _,text in PROMPTS]
    check(all(0<len(seq)<=32 for seq in ids),"panel length")
    requests = [(x,33,64,DISABLED) for x in ids]
    answers = baseline(requests,FAST)
    rows = [(x,k,DISABLED,"suffix") for x in ids for k in (1,33)]
    control = audit([(1,x,k,64,eos) for x,k,eos,_ in rows])
    test = run(rows)
    for a,b in zip(control,test,strict=True):
        check(a[:2]==b[:2],"causal state or logits")
    panel = []
    for i,((name,prompt),x,(out,_,_)) in enumerate(zip(PROMPTS,ids,answers,strict=True)):
        scores = model(input_ids=torch.tensor([x+out[:-1]]),use_cache=False).logits
        check(torch.isfinite(scores).all().item(),"finite")
        check(scores.argmax(-1)[0,len(x)-1:].tolist()==out==test[2*i+1][1],"uncached greedy")
        print(name,repr(prompt),"ids",x,"path",test[2*i+1][2],"output",repr(tok.decode(out)))
        panel.append(dict(name=name,ids=x,gold=out,digests=[control[2*i][0],control[2*i+1][0]]))
    data = json.dumps(dict(host=sha256(EXE.read_bytes()).hexdigest(),cases=panel)).encode()
    (ROOT/"fresh.json").write_bytes(data)
    print("PASS 198 fresh IDs against uncached full inference and 12 matched digests",sha256(data).hexdigest())


if __name__=="__main__":
    main()
