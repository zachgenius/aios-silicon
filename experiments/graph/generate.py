"""Optional text client for a local step image. The native request modes select and stop on-device or in the host."""
import argparse
from array import array
import json
from pathlib import Path
import struct
import subprocess
import sys
from tokenizers import Tokenizer


def generate(image,mode,tokenizer,prompt,count,eos):
    meta=json.loads((image/"manifest.json").read_text())
    tokens=tokenizer.encode(prompt).ids
    if mode=="hybrid":
        if (meta["optimization"]!="resident replay" or not tokens or not 1<=count<=64 or
                len(tokens)+count-1>64 or len(eos)>1):
            raise ValueError("hybrid requires 1–64 total positions and at most one stop ID")
        stop=eos[0] if eos else 0xffffffff
        payload=struct.pack("<4I"+"I"*len(tokens),64,len(tokens),count,stop,*tokens)
        data=subprocess.check_output([image.resolve()/"generate"],input=payload,timeout=90)
        submissions,seen,total,gpu,*ids=data.split()
        ids=list(map(int,ids))
        if (int(submissions)!=1 or not 0<len(ids)<=count or int(seen)!=len(tokens)+len(ids)-1
                or stop in ids[:-1] or (len(ids)<count and ids[-1]!=stop)):
            raise ValueError("invalid hybrid reply")
        print(f"prompt={len(tokens)} submissions=1 request_ms={total.decode()} gpu_ms={gpu.decode()}",file=sys.stderr)
        return tokenizer.decode(ids[:-1] if ids[-1]==stop else ids)
    step=meta["step"]
    if mode in ("window","chain","single"):
        if not 1<=len(tokens)<=32768 or not 1<=count<=64:
            raise ValueError("window requires 1 to 32768 prompt tokens and 1 to 64 outputs")
        binding=meta.get("binding")
        if binding and (mode=="chain" or len(tokens)+count-1>binding["capacity"]):
            raise ValueError("unsupported mode or input exceeds bound context")
        if eos and (not binding or len(eos)>1 or not 0<=eos[0]<meta["outputs"][0]["shape"][-1]):
            raise ValueError("window EOS needs a bound image and one valid stop ID")
        payload=struct.pack("<"+"I"*(len(tokens)+2+len(eos)),len(tokens),count,*eos,*tokens)
        if mode=="single" and (not binding or len(tokens)>4096 or not binding.get("single")):
            raise ValueError("single requires a verified single-submission image and at most 4096 prompt IDs")
        command="eos" if eos else ("chain" if mode=="chain" else "generate")
        if mode=="single":
            command="single-eos" if eos else "single"
        data=subprocess.check_output([image.resolve()/"window",command],input=payload)
        n,k,submits,pre,total,first_gpu,gpu,*ids=data.split()
        ids=list(map(int,ids))
        if (int(n)!=len(tokens) or not 1<=int(k)==len(ids)<=count or
                (len(ids)<count and ids[-1] not in eos) or any(x in eos for x in ids[:-1])):
            raise ValueError("invalid window reply")
        if mode=="single" and int(submits)!=1:
            raise ValueError("unexpected submissions")
        phase="" if mode in ("chain","single") else f"prefill_ms={pre.decode()} "
        print(f"prompt={len(tokens)} submissions={submits.decode()} {phase}"
              f"request_ms={total.decode()} gpu_ms={gpu.decode()}",file=sys.stderr)
        return tokenizer.decode(ids[:-1] if ids[-1] in eos else ids)
    if not tokens or count<1 or len(tokens)+count-1>min(64,step["capacity"]):
        raise ValueError("empty prompt or token count outside step capacity")
    if mode in ("batch","replay","pruned"):
        if mode=="pruned" and "prompt_prefix" not in meta:
            raise ValueError("image missing pruned prompt program")
        if ("prefill" not in meta and not meta.get("autonomous")) or len(eos)>1:
            raise ValueError("request mode needs a prefill or autonomous image and at most one EOS")
        stop=eos[0] if eos else 0xffffffff
        if eos and not 0<=stop<meta["outputs"][0]["shape"][-1]:
            raise ValueError("EOS outside vocabulary")
        payload=struct.pack("<4I"+"I"*len(tokens),0,len(tokens),count,stop,*tokens)
        data=subprocess.check_output([image.resolve()/"run",mode],input=payload)
        length,stopped,submits,visible,total,gpu,*ids=data.split()
        ids=list(map(int,ids))
        if not (len(ids)==int(length) and 0<len(ids)<=count and
                bool(int(stopped))==(ids[-1]==stop) and
                (len(ids)==count or ids[-1]==stop) and stop not in ids[:-1] and
                (mode=="batch" or int(submits)==1)):
            raise ValueError("invalid generation reply")
        print(f"submissions={submits.decode()} request_ms={total.decode()} gpu_ms={gpu.decode()}",file=sys.stderr)
        return tokenizer.decode(ids[:-1] if int(stopped) else ids)
    width=meta["outputs"][0]["bytes"]
    generated=[]
    with subprocess.Popen([image.resolve()/"run",mode],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        try:
            for i in range(len(tokens)+count-1):
                token=tokens[i] if i<len(tokens) else -1
                proc.stdin.write(struct.pack("<IIq",0,int(i==0),token))
                proc.stdin.flush()
                row=proc.stdout.read(width)
                if len(row)!=width:
                    raise RuntimeError("incomplete output from native step")
                if i+1>=len(tokens):
                    scores=array("f",row)
                    if sys.byteorder!="little":
                        scores.byteswap()
                    best=max(range(len(scores)),key=scores.__getitem__)
                    if best in eos:
                        break
                    generated.append(best)
        finally:
            proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError("step program failed")
    return tokenizer.decode(generated)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image",type=Path)
    cli.add_argument("tokenizer")
    src=cli.add_mutually_exclusive_group(required=True)
    src.add_argument("prompt",nargs="?")
    src.add_argument("--prompt-file",type=Path,help="read a UTF-8 prompt without truncation")
    cli.add_argument("--tokens",type=int,default=3)
    cli.add_argument("--eos",type=int,action="append",default=[])
    cli.add_argument("--mode",choices=("cpu","gpu","batch","replay","pruned","window","chain","single","hybrid"),default="gpu")
    args=cli.parse_args()
    print(generate(args.image,args.mode,Tokenizer.from_file(args.tokenizer),
                   args.prompt if args.prompt_file is None else args.prompt_file.read_text(encoding="utf-8"),
                   args.tokens,args.eos))
