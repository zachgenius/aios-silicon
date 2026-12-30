"""E363. Freeze refreshed first-step offers. This offline oracle is never timed."""
from hashlib import sha256
import json

import torch
from tokenizers import Tokenizer

from hybrid_original import SOURCE,original
from hybrid_replay import run as generate
from hybrid_validate import FAST,DISABLED
from lens_mtp import load_head,propose
from lens_validate import ROOT,EXE,check
from verify_check import image

FRESH = [
    ("weather","A cold front moves across a warm ocean. What happens to the air above the water?"),
    ("repair","To mend a torn page without damaging the printed text,"),
    ("mail","Dear Professor Ellis,\nI am writing to ask whether the seminar on Friday"),
    ("rust","fn count_even(numbers: &[i32]) -> usize {\n    "),
    ("french","Le dernier train venait de quitter la gare lorsque"),
    ("math","A bakery sells muffins in boxes of six. If I buy 8 boxes and share them among 4 friends,"),
]


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    raw = (ROOT/"panel.json").read_bytes()
    panel = json.loads(raw)
    check(len(panel["cases"])==10 and panel["host"]==sha256(EXE.read_bytes()).hexdigest(),"panel")
    print("panel",sha256(raw).hexdigest())
    model = original()
    layer,rotary = load_head(model)
    tokenizer = Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    ids = [tokenizer.encode(s,add_special_tokens=False).ids for _,s in FRESH]
    check(all(0<len(x)<=32 for x in ids),"capacity")
    gold = generate([(x,33,64,DISABLED) for x in ids],FAST)
    cases = [dict(name=c["name"],ids=c["ids"],goal=c["goal"],panel="frozen" if i<8 else "repeat")
             for i,c in enumerate(panel["cases"])]
    cases += [dict(name=name,ids=x,goal=y,panel="fresh")
              for (name,_),x,(y,_,_) in zip(FRESH,ids,gold,strict=True)]
    check(len({tuple(c["ids"]) for c in cases})==len(cases),"duplicate prompt")
    for c in cases:
        x,y = c["ids"],c["goal"]
        seq = x+y[:-1]
        r = model(input_ids=torch.tensor([seq]),use_cache=False,output_hidden_states=True)
        check(len(y)==33 and r.logits.argmax(-1)[0,len(x)-1:].tolist()==y,"source "+c["name"])
        anchors = list(range(len(x)-1,len(seq)-1))
        rows = propose(model,layer,rotary,r.hidden_states[-1][:,:-1],seq[1:],anchors,steps=1)
        c["offers"] = [v for v, in rows]
        for j in (0,15,31):
            i = anchors[j]
            short = model(input_ids=torch.tensor([seq[:i+1]]),use_cache=False,output_hidden_states=True)
            check(int(short.logits[0,-1].argmax())==seq[i+1],"anchor")
            one = propose(model,layer,rotary,short.hidden_states[-1],seq[1:i+2],[i],steps=1)
            check(one[0]==rows[j],"truncated prefix "+c["name"])
        hits = [a==b for a,b in zip(c["offers"],y[1:],strict=True)]
        j = 0
        route = ""
        while j+1<len(hits):
            advance = 1+int(hits[j])
            route += str(advance)
            j += advance
        c["path"] = route+"s"*(len(hits)-j)
        c["hits"] = sum(hits)
        print(c["panel"],c["name"],"prompt",x,"IDs",y,"hits",sum(hits),"path",c["path"])
    check(sum(c["hits"] for c in cases[:8])==184,"E360 drift")
    for label in ("frozen","fresh","repeat"):
        part = [c for c in cases if c["panel"]==label]
        path = "".join(c["path"] for c in part)
        print(label,"all hits",sum(c["hits"] for c in part),"of",32*len(part),
              "visited hits",path.count("2"),"of",path.count("1")+path.count("2"),
              "rejections",path.count("1"),"tail",path.count("s"))
    root = image(2)
    data = json.dumps(dict(host=sha256((root/"audit").read_bytes()).hexdigest(),
                           cases=cases),separators=(",",":")).encode()
    (root/"offers.json").write_bytes(data)
    print("PASS",len(cases)*33,"target IDs,",len(cases)*3,"isolated anchors, offers",sha256(data).hexdigest())


if __name__=="__main__":
    main()
