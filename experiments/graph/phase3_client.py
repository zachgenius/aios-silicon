"""Standard-library client for a trusted standalone Phase 3 directory."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def check_files(root,report):
    for name,sha in report["files"].items():
        require(Path(name).name==name,"file name")
        with (root/name).open("rb") as f:
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1<<20),b""):
                h.update(block)
        require(h.hexdigest()==sha,"file changed: "+name)


def ask(root,ids,count,stop=None,*,single=False):
    meta=json.loads((root/"manifest.json").read_text())
    cap=meta["binding"]["capacity"]
    vocab=meta["outputs"][0]["shape"][-1]
    limit=meta["binding"]["single"] if single else 32768
    valid=lambda x:type(x) is int and 0<=x<vocab
    require(isinstance(ids,list) and 0<len(ids)<=limit and all(map(valid,ids)),"invalid input IDs")
    require(type(count) is int and 1<=count<=64 and len(ids)+count-1<=cap,"output limit")
    require(stop is None or valid(stop),"stop ID")
    mode=("single-eos" if single else "eos") if stop is not None else ("single" if single else "generate")
    fields=[len(ids),count]+([] if stop is None else [stop])+ids
    wire=struct.pack(f"<{len(fields)}I",*fields)
    out=subprocess.run([root/"window",mode],input=wire,stdout=subprocess.PIPE,check=True,timeout=600)
    n,k,s,a,b,g,h,*tokens=out.stdout.split()
    tokens=list(map(int,tokens))
    require(int(n)==len(ids) and int(k)==len(tokens) and 0<len(tokens)<=count and all(map(valid,tokens)),
            "bad output")
    require((len(tokens)==count or tokens[-1]==stop) and stop not in tokens[:-1],"stop mismatch")
    require(int(s)>0 and (not single or int(s)==1),"submission count")
    require(all(math.isfinite(float(t)) and float(t)>0 for t in (a,b,g,h)),"timers")
    return dict(ids=tokens,submissions=int(s),first_selection_ms=None if single else float(a),
                request_ms=float(b),gpu_ms=float(h))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test",action="store_true")
    group.add_argument("--ids",type=int,nargs="+")
    cli.add_argument("--tokens",type=int,default=12)
    cli.add_argument("--eos",type=int)
    cli.add_argument("--single",action="store_true")
    args=cli.parse_args()
    root=Path(__file__).resolve().parent
    if args.self_test:
        report=json.loads((root/"acceptance.json").read_text())
        check_files(root,report)
        sample=report["verified"]
        ids=json.loads((root/"fixture.json").read_text())
        count=sample["outputs"]
        require(hashlib.sha256(struct.pack(f"<{len(ids)+2}I",len(ids),count,*ids)).hexdigest()==
                sample["request_sha256"],"test prompt")
        for single in (False,True):
            result=ask(root,ids,count,single=single)
            require(result["ids"]==sample["ids"],"test generation drift")
            print(json.dumps(result))
        print("PASS packaged files and 4K generation in both modes")
    else:
        print(json.dumps(ask(root,args.ids,args.tokens,args.eos,single=args.single)))


if __name__=="__main__":
    main()
