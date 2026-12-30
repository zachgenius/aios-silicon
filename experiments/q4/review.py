"""Review the two orders, raw prompts and output fingerprints from saved traces."""
import ast
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import median

from bench import NAMES,PROMPTS,review
from check import Text,check


def panel(path,order,tok):
    lines=Path(path).read_text().splitlines()
    check(lines[-1]=="Suite exit=0" and lines.count("Clean working tree")==1,"dirty or failed")
    check([l.split()[1] for l in lines if l.startswith("begin ")]==list(order),"wrong order")
    check(len([l for l in lines if l.startswith("background snapshot")])==4,"missing snapshots")
    check(any(l.startswith("E54 raw "+repr([(s,tok.encode(s)) for s in PROMPTS])+" cap 32 ") for l in lines),
          "bad input ids or caps")
    rows=[json.loads(l[7:]) for l in lines if l.startswith("sample ")]
    check(len(rows)==27,"row count")
    examples=set()
    for l in lines:
        if l.startswith("output "):
            _,name,i,raw=l.split(" ",3)
            examples.add((name,int(i)))
            digest=sha256(ast.literal_eval(raw).encode()).hexdigest()
            check([r["digest"] for r in rows if r["engine"]==name and
                   r["trial"]==0 and r["prompt"]==int(i)]==[digest],"output digest")
    check(examples=={(n,i) for n in order for i in range(len(PROMPTS))},"incomplete examples")
    buf=io.StringIO()
    with redirect_stdout(buf):
        review(rows)
    for l in buf.getvalue().splitlines():
        check(l in lines,"summary drift: "+l)
    return rows


def main():
    tok=Text()
    for text in (*PROMPTS,"The capital of France is","Two plus two equals",
                 "Once upon a time, a little bird","Can't stop 42!","  hello, world."):
        out=subprocess.check_output(["llama-tokenize","-m",os.environ["Q4_MODEL"],"--ids","--no-bos",
                                     "--no-escape","-p",text],text=True,stderr=subprocess.DEVNULL)
        check(ast.literal_eval(out.strip())==tok.encode(text),"tokenizer mismatch "+repr(text))
    print("Independent raw BPE matches 8 prompts")
    rows=[]
    check(sys.argv[1:] in ([],["--post-training"]), "unexpected arguments")
    studies=[("bench",NAMES)]
    if sys.argv[1:]:
        studies=[("after-bench",NAMES),("after-reverse",NAMES[::-1])]
    elif Path("results/2026-12-23-q4-reverse.txt").exists():
        studies.append(("reverse",NAMES[::-1]))
    for name,order in studies:
        batch=panel(f"results/2026-12-23-q4-{name}.txt",order,tok)
        if sys.argv[1:]:
            check(all(r["wall"]+0.01>=r["first"]+r["decode"] for r in batch),"clock mismatch")
            check(all(r["stop"]=="length" and r["after"]==31 and r["n"]==32 for r in batch),"counts")
            print(name)
            review(batch)
        rows+=batch
    for name in NAMES:
        a=[r for r in rows if r["engine"]==name]
        print(name,"N",len(a),"tokens",sum(r["n"] for r in a),
              "pooled median TTFT_ms, decode_tps, client_tps",
              round(median(r["first"] for r in a),2),
              round(median(1000*r["after"]/r["decode"] for r in a),2),
              round(median(1000*r["n"]/r["wall"] for r in a),2),
              "unique texts per prompt",[len({r["digest"] for r in a if r["prompt"]==i}) for i in range(3)])
    if sys.argv[1:]:
        splash=[r for r in rows if r["engine"]=="splash"]
        print("Splash accepted/drafted",sum(r["accepted"] for r in splash),sum(r["draft"] for r in splash))
    print("E54 reviewed",len(studies),"orders and",len(rows),"samples")


if __name__=="__main__":
    main()
