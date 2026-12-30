"""Native runner, independent cross-check and executable raw generation example."""
import argparse
import array
import math
import os
from pathlib import Path
import subprocess
from text import Text

ROOT=Path("build/q4")
V=248320


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def request(ids,count):
    check(1<=count<=64 and ids and len(ids)+count<=128,"request limits")
    return " ".join(map(str,[count,*ids]))+"\n"


def parse(line):
    fields=line.split()
    check(len(fields)>3 and fields[0]=="reply","incomplete reply")
    ids=list(map(int,fields[3:]))
    check(all(0<=x<V for x in ids),"bad output id")
    return float(fields[1]),float(fields[2]),ids


def validate(model,tok):
    cases=[("The capital of France is",6),("Two plus two equals",5),
           ("Once upon a time, a little bird",8),("The capital of France is",6)]
    inputs="".join(request(tok.encode(s),n) for s,n in cases)
    outputs=[]
    for engine in ("oracle","target"):
        file=ROOT/(engine+".f32")
        with open(ROOT/(engine+".stderr"),"w") as log:
            result=subprocess.run([ROOT/engine,model,file],input=inputs,text=True,stdout=subprocess.PIPE,stderr=log)
        diagnostics=(ROOT/(engine+".stderr")).read_text()
        if result.returncode:
            raise ValueError(diagnostics[-700:])
        print(*[s for s in diagnostics.splitlines() if "offloaded" in s or "AIOS Qwen4" in s],sep="\n")
        rows=[parse(line)[2] for line in result.stdout.splitlines()]
        check(len(rows)==len(cases) and rows[0]==rows[-1],"isolation")
        check(file.stat().st_size==sum(map(len,rows))*V*4,"logit file")
        outputs.append(rows)
    hits=total=0
    with open(ROOT/"oracle.f32","rb") as a,open(ROOT/"target.f32","rb") as b:
        for idx,((s,n),ref,got) in enumerate(zip(cases,*outputs)):
            check(len(got)==len(ref)==n,"unexpected early stop")
            errors=[]
            for u,v in zip(ref,got):
                x=array.array("f"); y=array.array("f")
                x.fromfile(a,V); y.fromfile(b,V)
                check(x.index(max(x))==u and y.index(max(y))==v,"argmax")
                err=math.sqrt(sum((j-k)**2 for j,k in zip(x,y))/sum(j*j for j in x))
                errors.append(err)
                hits+=u==v
                total+=1
                if u!=v:
                    print("divergence",idx,u,v,err)
            print("case",idx,repr(s),tok.encode(s),"target",got,repr(tok.decode(got)),"worst_rel",max(errors))
            check(got==ref and max(errors)<0.02,"cross-engine decision or logit mismatch")
    check(outputs[1][0][0]==11751 and tok.decode(outputs[1][0]).startswith(" Paris"),"France")
    for bad in ("0 42","65 42","1 -1","1 248320","1","1 1.0","1 "+"1 "*128):
        proc=subprocess.run([ROOT/"target",model],input=bad+"\n",text=True,capture_output=True)
        check(proc.returncode==1 and not proc.stdout,"bad request accepted")
    print("E53 PASS",hits,"of",total,"decisions, seven invalid requests rejected")


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--validate",action="store_true")
    cli.add_argument("--mode",choices=("batch","gpu1","gpu4","draft","mtp","replay","df2","df4","df8","dfauto"),help="Qwen4 generation control")
    cli.add_argument("--tokens",type=int,default=16)
    cli.add_argument("prompt",nargs="?")
    opts=cli.parse_args()
    t=Text()
    model=os.environ["Q4_MODEL"]
    if opts.validate:
        validate(model,t)
        return
    if not opts.prompt:
        cli.error("missing prompt")
    line=request(t.encode(opts.prompt),opts.tokens)
    env=os.environ.copy()
    if opts.mode:
        env.pop("AIOS_Q4_GROUP",None)
        env.pop("AIOS_Q4_DRAFT",None)
        env.pop("AIOS_Q4_MTP",None)
        env.pop("AIOS_Q4_ICB",None)
        if opts.mode=="mtp":
            env["AIOS_Q4_MTP"]="1"
        if opts.mode=="replay":
            env["AIOS_Q4_GROUP"]="4"
            env["AIOS_Q4_ICB"]="1"
        if opts.mode.startswith("gpu"):
            env["AIOS_Q4_GROUP"]=opts.mode[3:]
        if opts.mode=="draft":
            env["AIOS_Q4_DRAFT"]="1"
    exe="target"
    if opts.mode and opts.mode.startswith("df"):
        exe="flash"
        env["AIOS_Q4_FLASH"]=opts.mode[2:]
    raw=subprocess.check_output([ROOT/exe,model],input=line,text=True,env=env)
    print(t.decode(parse(raw)[2]))


if __name__=="__main__":
    main()
