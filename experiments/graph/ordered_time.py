"""Compare two verified 16-position programs with the same request protocol."""
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from select import select
from statistics import median,quantiles
import struct
import subprocess
import sys

from checked_replay import NO_EOS,reply,request
from ir import check


def workload(control,candidate,*,compact=False):
    for file,keys in [("verification",("request_sha256","score_sha256","checkpoint","continuations","context")),
                      ("manifest",("inputs","outputs","weights_sha256"))]:
        a,b=[json.loads((root/(file+".json")).read_text()) for root in (control,candidate)]
        check(all(a[key]==b[key] for key in keys),"unmatched "+file)
        if file=="verification":
            for d in (a,b):
                check(d["context"]==16 and d["pruned"]["terminal_bytes_exact"] and
                      d["score_sha256"]["cpu"]==d["score_sha256"]["gpu"],"unverified image")
            report=a
        else:
            if compact:
                check(0<len(a["ordered_simd"])==len(b["ordered_simd"]) and b["dispatches"]<a["dispatches"],
                      "expected compact SIMD schedule")
                print("dispatches",a["dispatches"],b["dispatches"])
            else:
                check(all(a[k]==b[k] for k in ("memory","dispatches","prompt_prefix")),"layout mismatch")
                check(not a.get("ordered_simd") and b.get("ordered_simd"),"expected scalar and ordered SIMD")
            print("SIMD projections",len(b["ordered_simd"]),"weight SHA256",a["weights_sha256"])
    data=(control/"sample.bin").read_bytes()
    check(data==(candidate/"sample.bin").read_bytes() and len(data)==64*16 and
          hashlib.sha256(data).hexdigest()==report["request_sha256"],"sample mismatch")
    print("identical standalone scores",report["score_sha256"]["gpu"])
    records=list(struct.iter_unpack("<IIq",data))
    cases=[]
    for stream,ids in enumerate(report["continuations"]):
        prompt=[tok for s,_,tok in records[:32] if s==stream and tok>=0]
        check(len(prompt)==(2,5)[stream] and len(prompt)+len(ids)==17,"expected E443 prompts")
        cases.append((stream,prompt,ids))
        seq=prompt+ids
        n=(10,16)[stream]
        cases.append((stream,seq[:n],seq[n:]))
    return cases


def compare(roots,cases,reverse,compact=False):
    print("mode pruned reverse",reverse)
    rows=[[] for _ in cases]
    with ExitStack() as stack:
        workers={}
        for k in (reverse,1-reverse):
            binary=(roots[k]/"run").resolve()
            print(k,roots[k],hashlib.sha256(binary.read_bytes()).hexdigest())
            p=stack.enter_context(subprocess.Popen([binary,"pruned"],cwd="/",stdin=subprocess.PIPE,
                                                   stdout=subprocess.PIPE,stderr=subprocess.PIPE))
            workers[k]=p
        try:
            order=[j for r in range(7) for j in (range(3,-1,-1) if (r+reverse)%2 else range(4))]
            for i,j in enumerate(order):
                stream,prompt,ids=cases[j]
                packet=request(stream,prompt,len(ids))
                pair={}
                for k in (i%2,1-i%2):
                    p=workers[k]
                    p.stdin.write(packet)
                    p.stdin.flush()
                    check(select([p.stdout],[],[],60)[0],"worker timeout")
                    pair[k]=reply(p.stdout.readline(4096),ids,NO_EOS,1)
                    check(all(math.isfinite(v) and v>0 for v in pair[k]),"timer")
                if i>=4:
                    a,b=pair[0],pair[1]
                    rows[j].append((a[1],b[1],a[2],b[2],a[0],b[0],i%2))
            for p in workers.values():
                p.stdin.close()
                check(p.wait(timeout=15)==0 and not p.stdout.read(),"worker output")
                log=p.stderr.read()
                print(log.decode().strip())
                check(b"requests=28 mode=pruned" in log,"worker count")
        finally:
            for p in workers.values():
                if p.poll() is None:
                    p.kill()
    for (_,prompt,ids),samples in zip(cases,rows,strict=True):
        check(len(samples)==6 and sum(x[-1] for x in samples)==3,"order")
        names="SIMD / compact" if compact else "scalar / SIMD"
        print(f"samples [{names} wall pair, GPU pair, first pair, candidate first in pair]",samples)
        pct=[100*(a-b)/a for a,b,*_ in samples]
        print("summary",json.dumps(dict(prompt=len(prompt),outputs=len(ids),submissions=[1,1],
              wall_ms=[median(x) for x in list(zip(*samples))[:2]],
              paired_percent=quantiles(pct,n=4,method="inclusive"),wins=sum(x>0 for x in pct))))


if __name__=="__main__":
    compact=sys.argv[3:]==["--compact"]
    check(len(sys.argv)==3 or compact,"expected two images and optional --compact")
    roots=list(map(Path,sys.argv[1:3]))
    cases=workload(*roots,compact=compact)
    for reverse in (0,1):
        compare(roots,cases,reverse,compact)
