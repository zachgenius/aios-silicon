"""Compare two llama.cpp KV types and the generated program on a longer decode."""
from contextlib import ExitStack
from pathlib import Path
from statistics import median
import hashlib
import json
import subprocess
import sys

from perf_window import idle_required
from test_window import record,prompt,check


def main(image):
    idle_required()
    path=Path("build/capture/perf")
    with (path/"compare.gguf").open("rb") as f:
        check(hashlib.file_digest(f,"sha256").hexdigest()=="0e5694b8d66c308be7ddb68a052acf3ede5151db6d4a2ef9879305d3b04ee89f","repack")
    ids=prompt(4096)
    count=64
    data=record(ids,count)
    print("payload",hashlib.sha256(data).hexdigest())
    cmds={"aios":[image/"window","generate"],"f16":[path/"external-4k"],"f32":[path/"external-f32"]}
    results={k:[] for k in cmds}
    expected={}
    with ExitStack() as stack:
        jobs={}
        for k,cmd in cmds.items():
            print(k,hashlib.sha256(cmd[0].read_bytes()).hexdigest())
            log=stack.enter_context((path/("kv-"+k+".log")).open("w"))
            jobs[k]=stack.enter_context(subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log))
        for j in range(-1,6):
            idle_required()
            order=list(jobs)
            i=j%3
            order=order[i:]+order[:i]
            if j>=3:
                order.reverse()
            for name in order:
                p=jobs[name]
                p.stdin.write(data if name=="aios" else ("64 4096 "+" ".join(map(str,ids))+"\n").encode())
                p.stdin.flush()
                fields=p.stdout.readline().split()
                if name=="aios":
                    n,c,s,a,b,pg,g,*out=fields
                    check((int(n),int(c),int(s))==(4096,64,17),"reply")
                else:
                    a,b,*out=fields
                first,total=float(a),float(b)
                output=list(map(int,out))
                check(len(output)==64 and 0<first<total and expected.setdefault(name,output)==output,"unstable")
                times=dict(first_ms=first,total_ms=total,decode_tps=63000/(total-first))
                print("trial",j,name,json.dumps(times))
                if j>=0:
                    results[name].append(times)
        for p in jobs.values():
            p.stdin.close()
            check(p.wait(timeout=30)==0,"exit status")
    for k,rows in results.items():
        print(k,"ids",expected[k])
        print(k,"median",{a:round(median(r[a] for r in rows),4) for a in rows[0]})
        log=(path/("kv-"+k+".log")).read_text()
        if k!="aios":
            check("offloaded 29/29" in log and f"K ({k})" in log and f"V ({k})" in log,"offload or KV")
            for line in log.splitlines():
                if "offloaded" in line or "cells," in line or "flash_attn " in line:
                    print(line)
            diff=[i for i,(x,y) in enumerate(zip(expected[k],expected["aios"],strict=True)) if x!=y]
            print(k,"common prefix with AIOS",diff[0] if diff else 64,"matching IDs",64-len(diff))
    idle_required()
    print("PASS all 64-output replies stable within each engine, compare differences separately")


if __name__=="__main__":
    main(Path(sys.argv[1]))
