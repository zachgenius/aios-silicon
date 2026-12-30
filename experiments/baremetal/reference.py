"""Prepare public prompt fixtures from E549 packages and independent source logits."""
from pathlib import Path
import sys, struct, json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"freestanding"))
from check_typed import CASES, load, sources
from tokenizers import Tokenizer
from build import check, digest
from generate_guest import PACK, NONE

@torch.no_grad()
def prepare(source, directory, out):
    meta=json.loads((directory/"guest.json").read_text())
    check(sources(source)==meta["source"],"source")
    check(digest(directory/"tokenizer.json")==meta["source"]["tokenizer.json"],"tokenizer")
    tokenizer=Tokenizer.from_file(str(directory/"tokenizer.json"))
    check(digest(directory/"program.inc")==meta["program"],"program")
    model=load(source,"causal-lm")
    out.mkdir(parents=True,exist_ok=True)
    for i,(text,count) in enumerate([("One",2),*CASES]):
        ids=tokenizer.encode(text,add_special_tokens=False).ids
        words=[len(ids),count,NONE,0,0,*ids]
        (out/f"{i}.req").write_bytes(PACK.pack(*words,*([0]*(581-len(words)))))
        ref=[]
        row=None
        past=None
        for j in range(count):
            z=model(input_ids=torch.tensor([ids if j==0 else ref[-1:]]),
                    past_key_values=past,use_cache=True)
            past=z.past_key_values
            row=z.logits[0,-1].float().numpy()
            check(np.isfinite(row).all(),"nonfinite")
            ref.append(int(row.argmax()))
        (out/f"{i}.ref").write_bytes(struct.pack(f"<{count}I",*ref)+row.astype("<f4").tobytes())
        print(directory.name,i,ids[:4],ref,flush=True)

if __name__=="__main__":
    torch.set_num_threads(4)
    prepare(*map(Path,sys.argv[1:]))
