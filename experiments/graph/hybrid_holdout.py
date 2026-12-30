"""Check the complete GPU transcript with an independent cold full-sequence forward."""
from hashlib import sha256
import struct

from tokenizers import Tokenizer
import torch

from hybrid_original import SOURCE, original
from hybrid_replay import EXE, check, run


@torch.no_grad()
def main(exe=EXE,prompts=("def fibonacci(n):\n    ", "The first five prime numbers are", "春天的早晨，")):
    torch.set_num_threads(4)
    model = original()
    tokenizer = Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    print("host",sha256(exe.read_bytes()).hexdigest())
    for text in prompts:
        ids = tokenizer.encode(text,add_special_tokens=False).ids
        check(1<=len(ids)<=64,"prompt length")
        # Intentionally disable EOS to reach the last legal position.
        limit = 65-len(ids)
        out,_,_ = run([(ids,limit,64,0xffffffff)],exe)[0]
        check(len(out)==limit,"coverage")
        tokens = ids+out[:-1]
        logits = model(input_ids=torch.tensor([tokens]),use_cache=False).logits
        check(torch.isfinite(logits).all().item() and logits.shape[1]==64,"full reference")
        gold = logits.argmax(-1)[0,len(ids)-1:].tolist()
        mismatches = [i for i,(a,b) in enumerate(zip(out,gold,strict=True)) if a!=b]
        print("prompt",repr(text),ids,"tokens",len(out),"mismatches",mismatches,
              "sha256",sha256(struct.pack(f"<{len(out)}I",*out)).hexdigest())
        print("sample",repr(tokenizer.decode(out[:20])))
        check(not mismatches,"cold teacher disagreement")
    print("PASS three held-out 64-position requests vs full uncached logits, all greedy IDs")


if __name__=="__main__":
    main()
