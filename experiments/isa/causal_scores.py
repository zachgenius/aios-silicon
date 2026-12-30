"""E149. Full rows from uncached source, compiled archive, native schedule and E125."""
import numpy as np
import torch
from causal_block import source,close,invoke,check,record,prompt,SOURCE,digest,Tokenizer


def verify():
    t=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    samples=[prompt(513),t.encode("The capital of Italy is").ids,
             t.encode("A triangle has how many sides?").ids,[42],
             *[prompt(n) for n in (31,32,255,256,257)],prompt(513)]
    count=4
    data=b"".join(record(x,count) for x in samples)
    print("input",digest(data),"lengths",[len(x) for x in samples])
    current=None
    for name in ("compiler","native","e125"):
        raw,_=invoke(name,"scores",data)
        scores=np.frombuffer(raw,"<f4").reshape(len(samples),count,151936)
        check(np.isfinite(scores).all() and np.array_equal(scores[0],scores[-1]),"scores or isolation")
        check(current is None or current==raw,"score bits changed on "+name)
        current=raw
        lines=invoke(name,"generate",data)[0].splitlines()
        for tokens,r,line in zip(samples,scores,lines,strict=True):
            fields=line.split()
            check(list(map(int,fields[:2]))==[len(tokens),count] and
                  list(map(int,fields[7:]))==r.argmax(1).tolist(),"feedback")
        print(name,"score bytes",len(raw),"digest",digest(raw),"IDs",scores[1].argmax(1).tolist())
    model=source()
    with torch.no_grad():
        for tokens,r in zip(samples,scores,strict=True):
            out=r.argmax(1).tolist()
            x=torch.tensor([tokens+out[:-1]])
            want=model(input_ids=x,use_cache=False,logits_to_keep=count).logits[0].numpy()
            print("source",len(tokens),out,t.decode(out))
            close(r,want)
            check(out==want.argmax(1).tolist(),"source greedy drift")
    print("PASS",len(samples)*count,"full rows per engine, uncached source, tile boundaries and GPU feedback")


if __name__=="__main__":
    verify()
