"""E319. Matched fixed-length 32 and 64 token continuations. No worker changes."""
import hashlib
from pathlib import Path
import random
import subprocess
import tempfile
import time
import numpy as np
from tokenizers import Tokenizer

from ir import check
from test_window import prompt, record
from wide_check import image, invoke, cache

CONTROL = "7eee498a35906b5b240de7bd7b2472d9e7ba8ebbc23da058e1f8e4f6b8880db0"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def fixtures():
    path = Path("models/qwen3/tokenizer.json")
    check(digest(path.read_bytes())=="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4","tokenizer")
    t = Tokenizer.from_file(str(path))
    def ids(s):
        return t.encode(s,add_special_tokens=False).ids
    notes = ids("".join(f"Plot {j} had {13*j%53} seedlings after {3*j%17} rainy days. "
                        for j in range(500)))
    story = ids("\n\nWrite the next paragraph of this story. At dawn the greenhouse was locked from the inside. "
                "Nora found a trail of wet footprints leading to a shelf of empty pots. She")
    pattern = ids(" Inspect the inlet valve. Record the pressure in the blue log. Close the hatch and sign the form.\n")
    out = {"control":prompt(4096)}
    for n in (256,4096):
        out[f"story{n}"] = notes[:n-len(story)]+story
        out[f"repeat{n}"] = (pattern*((n+100)//len(pattern)))[:n]
    check(digest(record(out["control"],32))==CONTROL and
          all(len(x)==(256 if k.endswith("256") else 4096) for k,x in out.items()),"fixture")
    return out


def cases(data):
    return [(name,k) for name in data for k in ((32,) if name=="control" else (32,64))]


def scores(root,ids,k):
    raw,_ = invoke(root,"scores",record(ids,k))
    logits = np.frombuffer(raw,"<f4").reshape(k,151936)
    check(np.isfinite(logits).all(),"finite logits")
    return raw,logits.argmax(axis=1).tolist()


def gate(data):
    wide,wp = image("wide")
    mixed,mp = image("mixed")
    check(wp["weights_sha256"]==mp["weights_sha256"],"constant image")
    gold = {}
    for name,ids in data.items():
        k = 32 if name=="control" else 64
        raw,gold[name] = scores(wide,ids,k)
        ref,_ = scores(mixed,ids,k)
        check(raw==ref,"all vocabulary rows "+name)
        size = (len(ids)+k-1)*229376
        state = cache(wide,record(ids,k),size)
        check(state==cache(mixed,record(ids,k),size),"active state "+name)
        if name=="control":
            check(digest(raw)=="da46e010201fcbc4176d954988b48e2e28c75b51a18831a2320a9de08c6d0ee3" and
                  state=="ef11e75db0223274311541d7b1d3f692d8a7dbcc3e63c64b910e6611d6c5ea45","E311")
        print("gate",name,k,digest(record(ids,k)),digest(raw),size,state)
        print("tokens",name,*gold[name])
    return wide,gold


def panel(data,wide,gold):
    from pair_time import read, unpack
    order = cases(data)
    check(len(order)*7<=64,"worker cap")
    rng = random.Random(319)
    with tempfile.TemporaryFile() as log, subprocess.Popen([wide/"window","generate"],stdin=subprocess.PIPE,
                                                           stdout=subprocess.PIPE,stderr=log) as p:
        try:
            for j in range(-1,6):
                if j>=0:
                    if j%2:
                        order.reverse()
                    else:
                        rng.shuffle(order)
                for name,k in order:
                    ids = data[name]
                    payload = record(ids,k)
                    time.sleep(.18)
                    begin = time.monotonic_ns()
                    line = read(p,payload)
                    wall = (time.monotonic_ns()-begin)/1e6
                    tokens,values = unpack(line,ids,k)
                    commands,first,total,fg,tg = values.tolist()
                    check(tokens==gold[name][:k],"trajectory")
                    check(commands==1+(len(ids)+511)//512 and 0<fg<=first<=total<=wall+.2
                          and 0<tg-fg<=total-first+.2,"native clock")
                    print("trial",j,name,k,int(commands),*(round(x,6) for x in (first,total-first,wall,fg,tg-fg)),
                          digest(bytes(np.array(tokens,"<u4"))))
                    check(first<1550 and (total-first)/(k-1)<13.25,"slowdown, reject entire panel")
        finally:
            p.stdin.close()
        check(p.wait(timeout=30)==0,"resident worker")
        log.seek(0)
        print(log.read().decode().strip())
    print("PASS exact histories, resident isolation, bounded submissions and paired continuation lengths")


if __name__=="__main__":
    from pair_time import snapshot
    snapshot()
    data = fixtures()
    panel(data,*gate(data))
    snapshot()
