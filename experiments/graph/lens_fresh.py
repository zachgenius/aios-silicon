"""E356. Freeze native per-depth greedy readouts and independent uncached targets."""
from hashlib import sha256
import json

import torch
from tokenizers import Tokenizer

from hybrid_original import original,SOURCE
from hybrid_replay import run as generate
from hybrid_validate import FAST,DISABLED
from lens_validate import ALL,FULL,EXE,ROOT,run,check

PROMPTS = [
    ("story","The lighthouse keeper opened the envelope and found"),
    ("explain","How do bees tell other bees where to find flowers?\n"),
    ("code","def merge_intervals(intervals):\n    \"\"\"Merge overlapping intervals and return the sorted result.\"\"\"\n    "),
    ("arithmetic","A train travels 180 km in three hours. At the same speed, how far will it travel in five hours?"),
    ("chinese","清晨，山脚下的小村庄里传来一阵奇怪的声音。"),
    ("science","When water freezes inside a sealed glass bottle, the bottle sometimes breaks because"),
    ("dialogue","Maya: Did you remember to bring the tickets?\nEvan:"),
    ("sql","Write a SQL query to count the number of orders per customer.\nSELECT"),
    ("week"," Mon Tue Wed Thu Fri Sat Sun Mon Tue Wed Thu Fri Sat Sun Mon Tue"),
    ("periodic"," north east south west north east south west north east south west north east"),
]


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    tokenizer = Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    ids = [tokenizer.encode(s,add_special_tokens=False).ids for _,s in PROMPTS]
    check(all(0<len(x)<=32 for x in ids),"position cap")
    gold = [y for y,_,_ in generate([(x,33,64,DISABLED) for x in ids],FAST)]
    obs = run([(ALL,FULL,len(x),33,x+y[:-1]) for x,y in zip(ids,gold,strict=True)])
    model = original()
    panel = []
    for i,((name,text),x,y,(layers,_,_)) in enumerate(zip(PROMPTS,ids,gold,obs,strict=True)):
        # Find the upstream leaf that emitted the final hidden state by
        # identity. Never apply a handwritten RMS or a named layer template.
        seen,handles = [],[]
        def watch(module,args,out):
            if isinstance(out,torch.Tensor) and out.ndim==3 and out.shape[-1]==model.config.hidden_size:
                seen.append((module,out))
        if i==0:
            handles = [m.register_forward_hook(watch) for m in model.modules() if not list(m.children())]
        try:
            result = model(input_ids=torch.tensor([x+y[:-1]]),use_cache=False,output_hidden_states=True)
        finally:
            for h in handles:
                h.remove()
        check(torch.isfinite(result.logits).all().item() and len(result.hidden_states)==FULL+1,"source rows")
        check(y==layers[-1]==result.logits.argmax(-1)[0,len(x)-1:].tolist(),"cold target "+name)
        if i==0:
            norm, = [m for m,v in seen if v is result.hidden_states[-1]]
            print("upstream terminal transform",type(norm).__name__)
        # Validate the readout independently at the prompt boundary.
        v = torch.cat([h[:,len(x)-1:len(x)] for h in result.hidden_states[:-1]],dim=1)
        probe = model.get_output_embeddings()(norm(v))
        check(torch.isfinite(probe).all().item() and
              probe.argmax(-1)[0].tolist()==[row[0] for row in layers[:-1]],"source lens "+name)
        print(name,"prompt",repr(text),"n",len(x),"IDs",y)
        panel.append(dict(name=name,ids=x,goal=y,layers=layers))
    data=json.dumps(dict(host=sha256(EXE.read_bytes()).hexdigest(),cases=panel),separators=(",",":")).encode()
    (ROOT/"panel.json").write_bytes(data)
    print("PASS 330 target selections and",len(panel)*FULL,"intermediate prompt readouts against uncached source",
          "panel",sha256(data).hexdigest())


if __name__=="__main__":
    main()
