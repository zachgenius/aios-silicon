"""Warm single-request comparison. Only locally launched children are stopped."""
from contextlib import contextmanager
from hashlib import file_digest,sha256
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import secrets
import re
import signal
import socket
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from load_guard import idle_required
from check import ROOT,Text,check,parse,request

PROMPTS=("The capital of Japan is","Write a Python function to sort a list.",
         "Once upon a time, in a small village near the sea,")
CAP=32
NAMES=("target","flash","oracle","splash") if os.getenv("Q4_STAGE")=="engines" else ("target","oracle","splash")


@contextmanager
def child(args,name,env=None):
    path=ROOT/(name+".logfile")
    with path.open("w") as log:
        p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=log if name=="splash" else subprocess.PIPE,
                           stderr=log,env=env,text=True,start_new_session=True)
        try:
            yield p
        finally:
            p.stdin.close()
            if name=="splash" and p.poll() is None:
                os.killpg(p.pid,signal.SIGINT)
            try:
                p.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGTERM)
                p.wait(timeout=20)


@contextmanager
def native(name,model,tok):
    env=None
    if os.getenv("Q4_STAGE")=="engines":
        env={k:v for k,v in os.environ.items() if not k.startswith("AIOS_Q4_")}
        if name=="flash":env.update(AIOS_Q4_FLASH="2",AIOS_Q4_VERIFY="fast")
    with child([ROOT/name,model],name,env) as p:
        def run(ids):
            line=request(ids,CAP)
            start=time.monotonic()
            p.stdin.write(line)
            p.stdin.flush()
            reply=p.stdout.readline()
            wall=1000*(time.monotonic()-start)
            t,d,out=parse(reply)
            return dict(n=len(out),first=t,decode=d,after=len(out)-1,wall=wall,
                        stop="stop" if out[-1] in (248044,248046) else "length",text=tok.decode(out))
        yield run


@contextmanager
def splash(model,draft,verify="auto"):
    with open(Path(draft)/"model.safetensors","rb") as f:
        sha=file_digest(f,"sha256").hexdigest()
        check(sha=="9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1","draft hash")
        print("DFlash2 sha256",sha)
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    key=secrets.token_hex(24)
    args=["splash","serve","--model","local/qwen4-pi070","--model-dir",model,
          "--draft-model",draft,"--host","127.0.0.1","--port",str(port),
          "--offline","--language-only","--no-webui","--max-context","2048",
          "--max-memory","36G","--weights","original","--disable-ane","--max-concurrent-requests","1"]
    args.extend(["--verify-rows",verify])
    def http(route,body=None):
        conn=HTTPConnection("127.0.0.1",port,timeout=120 if body else 3)
        try:
            headers={"Content-Type":"application/json","Authorization":"Bearer "+key}
            conn.request("GET" if body is None else "POST",route,json.dumps(body) if body else None,headers)
            r=conn.getresponse()
            data=r.read()
            check(r.status==200,f"Splash {r.status} {data[:240]!r}")
            return json.loads(data)
        finally:
            conn.close()
    with TemporaryDirectory(dir=ROOT) as tmp:
        env=dict(os.environ,SPLASH_DATA_DIR=str(Path(tmp).resolve()),SPLASH_API_KEY=key)
        with child(args,"splash",env) as p:
            deadline=time.monotonic()+240
            while time.monotonic()<deadline:
                idle_required()
                check(p.poll() is None,"Splash exited, inspect build/q4/splash.logfile")
                try:
                    http("/ready")
                    break
                except (OSError,ValueError):
                    time.sleep(1)
            else:
                raise RuntimeError("Splash readiness timeout")
            def run(ids):
                body=dict(prompt=ids,temperature=0,top_k=1,top_p=1,min_p=0,
                          repetition_penalty=1,presence_penalty=0,frequency_penalty=0,
                          max_tokens=CAP,cache_salt=secrets.token_hex(12),stream=False)
                start=time.monotonic()
                r=http("/v1/completions",body)
                wall=1000*(time.monotonic()-start)
                t=r["timings"]
                c=r["choices"][0]
                check(t["cache_n"]==0 and t["prompt_n"]==len(ids),"cache or prompt drift")
                return dict(n=t["predicted_n"],first=t["prompt_ms"],decode=t["predicted_ms"],
                            after=r["metrics"]["decode"]["tokens"],wall=wall,stop=c["finish_reason"],
                            cycles=r["metrics"].get("speculation",{}).get("cycles",0),
                            text=c["text"],draft=t.get("draft_n",0),accepted=t.get("draft_n_accepted",0))
            yield run


def draft_counts(rows,log):
    # Resident flash workers log proposals separately. Exclude the three warmups.
    requests=re.findall(r"draft proposed=(\d+) accepted=(\d+) rejections=(\d+) decode_calls=(\d+) ids=(\d+)",log)
    check(len(requests)==12,"flash accounting")
    group=[r for r in rows if r["engine"]=="flash"]
    for row,values in zip(group,requests[3:],strict=True):
        n,a,reject,calls,k=map(int,values)
        check(a+reject==n and calls+a==k-1 and k==row["n"],"width two ledger")
        row.update(draft=n,accepted=a)

def review(rows):
    if "flash" in NAMES:draft_counts(rows,(ROOT/"flash.logfile").read_text())
    seen={}
    for name in NAMES:
        group=[r for r in rows if r["engine"]==name]
        check(len(group)==9 and {(r["trial"],r["prompt"]) for r in group}==
              {(t,i) for t in range(3) for i in range(3)},"missing trial")
        for r in group:
            check(0<r["after"]<r["n"]<=CAP and r["stop"] in ("length","stop"),"counts")
            check(all(math.isfinite(r[k]) and r[k]>0 for k in ("first","decode","wall")),"timing")
            check(r["stop"]!="length" or r["n"]==CAP,"truncated")
            if name=="splash":
                check(0<=r["accepted"]<=min(r["draft"],r["n"]),"speculation")
            seen[name,r["trial"],r["prompt"]]=r["digest"]
        dec=[1000*r["after"]/r["decode"] for r in group]
        end=[1000*r["n"]/r["wall"] for r in group]
        print(name,"tokens",sum(r["n"] for r in group),"TTFT_ms",round(median(r["first"] for r in group),2),
              "median_decode_tps",round(median(dec),2),"range",round(min(dec),2),round(max(dec),2),
              "median_client_tps",round(median(end),2),"accepted/drafted",
              sum(r.get("accepted",0) for r in group),sum(r.get("draft",0) for r in group))
    if "flash" in NAMES:
        log=(ROOT/"flash.logfile").read_text()
        check(len(re.findall(r"df width=2 cycles=[1-9]\d* .*variant=63",log))==12,"width and fast verifier")
        check(all(seen["flash",t,i]==seen["target",t,i] for t in range(3) for i in range(3)),"draft drift")
        print("flash width 2 variant 63, matching output text 9 of 9")
    for name in ("oracle","splash"):
        print(name,"matching output text with target",sum(seen[name,t,i]==seen["target",t,i]
                                                          for t in range(3) for i in range(3)),"of 9")


def load_snapshot():
    stats=subprocess.check_output(["ioreg","-r","-c","AGXAccelerator","-d","1"],text=True)
    fields=re.findall(r'"(Renderer Utilization %|Device Utilization %|In use system memory)"=(\d+)',stats)
    print("background snapshot",dict(fields),flush=True)


def main():
    tok=Text()
    model=os.environ["Q4_MODEL"]
    prompts=[tok.encode(s) for s in PROMPTS]
    print("E54 raw",list(zip(PROMPTS,prompts)),"cap",CAP,"greedy, batch=1, no prompt reuse")
    rows=[]
    order=NAMES[::-1] if os.getenv("Q4_STAGE")=="reverse" else NAMES
    for name in order:
        idle_required()
        load_snapshot()
        print("begin",name,flush=True)
        ctx=splash(model,os.environ["Q4_DRAFT"]) if name=="splash" else native(name,model,tok)
        with ctx as run:
            for ids in prompts:
                idle_required()
                run(ids)
            for trial in range(3):
                for j in range(3):
                    i=(trial+j)%3
                    idle_required()
                    r=run(prompts[i])
                    idle_required()
                    text=r.pop("text")
                    r.update(engine=name,trial=trial,prompt=i,digest=sha256(text.encode()).hexdigest())
                    print("sample",json.dumps(r,sort_keys=True),flush=True)
                    if not trial:
                        print("output",name,i,repr(text))
                    rows.append(r)
    load_snapshot()
    review(rows)


if __name__=="__main__":
    main()
