"""Fast 4096+12 matched comparison. All engines resident, one in flight."""
from contextlib import ExitStack
from statistics import median
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from perf_window import idle_required
from test_window import ROOT,check,record,prompt


def main(candidate=None):
    idle_required()
    ids=prompt(4096)
    data=record(ids,12)
    print("request",hashlib.sha256(data).hexdigest())
    path=Path("build/capture/perf")
    with open(path/"compare.gguf","rb") as f:
        check(hashlib.file_digest(f,"sha256").hexdigest()=="0e5694b8d66c308be7ddb68a052acf3ede5151db6d4a2ef9879305d3b04ee89f","repack")
    expected=[21718,13,576,6722,315,9625,374,12095,13,576,6722,315]
    cmds={"tiled":[ROOT/"window","generate"],"vector":[ROOT/"window","baseline"],
          "llama":[path/"external-4k"]}
    tile=64
    if candidate:
        tile=json.loads((candidate/"manifest.json").read_text())["prefill"]["width"]
        check(tile in (64,128,256),"width")
        cmds={"candidate":[candidate/"window","generate"],"tiled":cmds["tiled"],"llama":cmds["llama"]}
        a=json.loads((candidate/"manifest.json").read_text())
        b=json.loads((ROOT/"manifest.json").read_text())
        check(a["weights_sha256"]==b["weights_sha256"],"compiled weights")
        print("native weights",a["weights_sha256"],"candidate tile",tile)
    names=list(cmds)
    results={k:[] for k in names}
    with ExitStack() as ctx:
        processes={}
        for k,cmd in cmds.items():
            print(k,hashlib.sha256(cmd[0].read_bytes()).hexdigest())
            log=ctx.enter_context((path/(k+"-4k.log")).open("w"))
            processes[k]=ctx.enter_context(subprocess.Popen(cmd,stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE,stderr=log))
        for rep in range(-1,6):
            idle_required()
            j=rep%3
            order=names[j:]+names[:j]
            if rep>=3:
                order.reverse()
            for k in order:
                p=processes[k]
                p.stdin.write(("12 4096 "+" ".join(map(str,ids))+"\n").encode() if k=="llama" else data)
                p.stdin.flush()
                f=p.stdout.readline().split()
                if k=="llama":
                    a,b,*out=f
                else:
                    n,c,s,a,b,pg,g,*out=f
                    check([int(n),int(c),int(s)]==[4096,12,4096//tile+1 if k=="candidate" else 65],"header")
                first,total=float(a),float(b)
                check(list(map(int,out))==expected and 0<first<total,"tokens or timers")
                r=dict(first_ms=first,request_ms=total,prompt_tps=4096000/first,
                       decode_tps=11000/(total-first))
                print("trial",rep,k,json.dumps(r),flush=True)
                if rep>=0:
                    results[k].append(r)
        for p in processes.values():
            p.stdin.close()
            check(p.wait(timeout=30)==0,"engine")
    info=(path/"llama-4k.log").read_text()
    for line in info.splitlines():
        if "offloaded" in line or "cells," in line or "n_ubatch " in line:
            print(line)
    check("offloaded 29/29" in info,"llama offload")
    idle_required()
    for k,rows in results.items():
        print(k,"median",{a:round(median(r[a] for r in rows),3) for a in rows[0]})
        if k!=names[0]:
            ratios=[r["request_ms"]/s["request_ms"] for r,s in zip(rows,results[names[0]],strict=True)]
            print(k,"vs",names[0],round(median(ratios),4),names[0],"wins",sum(x>1 for x in ratios),"/ 6")
    if candidate:
        for key in ("first_ms","request_ms"):
            base,ours,ref=([r[key] for r in results[k]] for k in ("tiled","candidate","llama"))
            deltas=[(a-b,b-c,a-c) for a,b,c in zip(base,ours,ref,strict=True)]
            print(key,"paired saved / remaining / original gap ms",list(map(median,zip(*deltas))))
            print(key,"paired remaining vs llama %",round(100*median(b/c-1 for b,c in zip(ours,ref)),2))
            if median(base)>median(ref):
                print(key,"gap closed using medians %",round(100*(median(base)-median(ours))/(median(base)-median(ref)),2))
    print("PASS 18 matched 4096+12 trials after 3 discarded warmups",expected)


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
