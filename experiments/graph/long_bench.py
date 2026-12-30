"""Matched cold-process and warm, single-request trials on the 4K fixture."""
from contextlib import ExitStack
import hashlib
import itertools
import json
import math
from pathlib import Path
from select import select
from statistics import median,quantiles
import subprocess
import sys
import tempfile
import time

from ir import check
from test_window import prompt,record

CONTROL=Path("build/capture/perf/compare.gguf")
REPACK="0e5694b8d66c308be7ddb68a052acf3ede5151db6d4a2ef9879305d3b04ee89f"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def build_controls(tmp):
    check(digest(CONTROL)==REPACK,"external weight repack")
    print("external BF16",REPACK)
    cmd=["xcrun","clang++","-x","c++","-std=c++20","-O3","-Wno-deprecated-declarations",
         "-DAIOS_LONG_CONTROL","-DAIOS_4K"]
    for lib in ("llama.cpp","ggml"):
        path=Path("/opt/homebrew/opt")/lib
        cmd+=["-I"+str(path/"include"),"-L"+str(path/"lib")]
    for name in ("default","f32"):
        flags=["-DAIOS_CACHE_f32"] if name=="f32" else []
        subprocess.run([*cmd,*flags,Path(__file__).with_name("control.mm"),"-lllama","-lggml","-lggml-base",
                        "-o",tmp/name],check=True)


def bench(image,tmp,single=False):
    report=json.loads((image/"acceptance.json").read_text())
    check(all(digest(image/name)==sha for name,sha in report["files"].items()),"deployment file changed")
    expected=report["verified"]
    ids=prompt(4096)
    raw=record(ids,32)
    check(hashlib.sha256(raw).hexdigest()==expected["request_sha256"],"fixture")
    text=("32 4096 "+" ".join(map(str,ids))+"\n").encode()
    commands={"native":[image/"window","generate"]}
    build_controls(tmp)
    commands["default"]=[tmp/"default"]
    if single:
        check(report["single"]["recall"]==4,"missing single-command audit")
        commands["single"]=[image/"window","single"]
    else:
        commands["f32"]=[tmp/"f32"]
    for name,cmd in commands.items():
        print(name,"sha256",digest(cmd[0]))
    seen={}
    results={k:[] for k in commands}
    cold={k:[] for k in commands}

    def start(stack,name):
        log=stack.enter_context(tempfile.TemporaryFile())
        tick=time.monotonic()
        p=stack.enter_context(subprocess.Popen(commands[name],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log))
        stack.callback(lambda: p.kill() if p.poll() is None else None)
        return p,log,tick

    def trial(key,job,label):
        p,log,tick=job
        native=key in ("native","single")
        begin=time.monotonic()
        p.stdin.write(raw if native else text)
        p.stdin.flush()
        check(select([p.stdout],[],[],120)[0],"response timeout")
        fields=p.stdout.readline(8192).split()
        end=time.monotonic()
        if not fields:
            log.seek(0)
            raise ValueError(log.read().decode()[-600:])
        stats={}
        if native:
            n,k,s,a,b,pg,g,*tokens=fields
            check((int(n),int(k))==(4096,32) and int(s)==(1 if key=="single" else 9),"native header")
            stats.update(submissions=int(s),gpu_first=float(pg),gpu_total=float(g))
        else:
            a,b,*tokens=fields
        out=list(map(int,tokens))
        check(len(out)==32 and out==seen.setdefault(key,out),"unstable output")
        if native:check(out==expected["ids"],"native token drift")
        first,total=float(a),float(b)
        check(0<total and math.isfinite(total),"timers")
        stats.update(total_ms=total,client_ms=(end-begin)*1000)
        if key=="single":
            check(first==total and stats.pop("gpu_first")==stats["gpu_total"],"unexpected phase boundary")
        else:
            check(0<first<total,"phase timers")
            stats.update(first_ms=first,decode_ms=total-first,prompt_tps=4096000/first,decode_tps=31000/(total-first))
        if label=="fresh":
            stats["launch_to_reply_ms"]=1000*(end-tick)
            cold[key].append(stats["launch_to_reply_ms"])
        elif label!="warmup":
            results[key].append(stats)
        print("trial",label,key,json.dumps(stats))

    def finish(name,job,verbose=False):
        p,log,_=job
        p.stdin.close()
        check(p.wait(timeout=30)==0 and not p.stdout.read(),"worker exit")
        log.seek(0)
        info=log.read().decode()
        if name in ("default","f32"):
            check("offloaded 29/29" in info and ("K (f32)" if name=="f32" else "K (f16)") in info,
                  "llama.cpp placement or KV")
        else:
            check("GPU Apple M3 Max" in info,"placement")
        if verbose:
            for line in info.splitlines():
                if any(k in line for k in ("offloaded","cells,","n_ubatch ","GPU Apple","flash_attn ")):
                    print(name,line.strip())

    keys=list(commands)
    for j in range(len(keys)):
        for name in keys[j:]+keys[:j]:
            with ExitStack() as stack:
                job=start(stack,name)
                trial(name,job,"fresh")
                finish(name,job)
    with ExitStack() as stack:
        workers={}
        for name in keys:
            workers[name]=start(stack,name)
            trial(name,workers[name],"warmup")
        orders=list(itertools.permutations(keys))
        for index,order in enumerate(orders if len(keys)==3 else orders*3):
            for name in order:
                trial(name,workers[name],index)
        for name in workers:finish(name,workers[name],True)
    for key,rows in results.items():
        check(len(rows)==6,"trial count")
        print(key,"IDs",seen[key],"agreement",sum(a==b for a,b in zip(seen[key],expected["ids"],strict=True)))
        print(key,"fresh median",round(median(cold[key]),2),"warm medians",
              json.dumps({k:round(median(r[k] for r in rows),3) for k in rows[0]}))
        if key=="native":continue
        for field in ("first_ms","decode_ms","total_ms","client_ms"):
            if field not in rows[0]:continue
            diff=[a[field]-b[field] for a,b in zip(results["native"],rows,strict=True)]
            print("native minus",key,field,"paired quartiles",quantiles(diff,n=4,method="inclusive"),
                  "native wins",sum(x<0 for x in diff))
    print("PASS timing protocol, review agreement before comparing")


if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir="build/capture") as tmp:
        check(sys.argv[2:] in ([],["--single"]),"expected deployment and optional --single")
        bench(Path(sys.argv[1]),Path(tmp),single=bool(sys.argv[2:]))
