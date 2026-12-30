"""Reference equivalence including all logits and every active KV position."""
from hashlib import sha256
from pathlib import Path
from random import Random
import struct
import sys
from tempfile import TemporaryDirectory

from ir import check
from reason import verify,worker
from stream_build import build
from test_window import prompt,record

VOCAB = 151936


def hash_bytes(p,count):
    h = sha256()
    while count:
        buf = p.stdout.read(min(1<<20,count))
        check(buf,"short audit output")
        h.update(buf)
        count -= len(buf)
    return h.hexdigest()


def validate(image,exe):
    rng = Random(517)
    cases = [(prompt(4096),32)]
    for n in (1,2,31,32,33,63,64,127,128,191,255,256,257,269,511,512,513,544,777):
        cases.append(([rng.randrange(151643) for _ in range(n)],3))
    cases.append(cases[4])
    total = 0
    for mode in ("scores","single-audit"):
        with worker([image/"window",mode]) as ref, worker([exe,mode]) as opt:
            for ids,k in cases:
                results = []
                for p in (ref,opt):
                    p.stdin.write(record(ids,k))
                    p.stdin.flush()
                    if mode=="scores":
                        values = [hash_bytes(p,VOCAB*4) for _ in range(k)]
                        results.append(sha256("".join(values).encode()).hexdigest())
                    else:
                        logits = hash_bytes(p,VOCAB*4)
                        cache = hash_bytes(p,56*8*(len(ids)+k-1)*128*4)
                        results.append((logits,cache))
                print("check",mode,len(ids),k,*results)
                check(results[0]==results[1],"numerical drift")
                if mode=="scores":
                    total += k
    with worker([exe,"single"]) as p:
        p.stdin.write(record(prompt(32),64))
        p.stdin.flush()
        fields = p.stdout.readline().split()
        check(len(fields)==71 and list(map(int,fields[:3]))==[32,64,1],"single command")
        stop = int(fields[7])
    with worker([exe,"single-eos"]) as p:
        ids = prompt(32)
        p.stdin.write(struct.pack("<35I",32,64,stop,*ids))
        p.stdin.flush()
        fields = p.stdout.readline().split()
        check(len(fields)==8 and int(fields[-1])==stop and int(fields[1])==1,"EOS")
    print("PASS exact",total,"rows",total*VOCAB,"scores",len(cases),
          "single-command final rows and full active caches, replay, 64 tokens, EOS")


if __name__=="__main__":
    image,compiler,packed = (Path(x).resolve() for x in sys.argv[1:4])
    verify(image)
    with TemporaryDirectory(dir="build/capture") as tmp:
        validate(image,build(image,compiler,Path(tmp).resolve()/"check",16,4,packed))
