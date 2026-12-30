"""An untimed, controlled Qwen3 retrieval probe in a single 8K guest session."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from check_feedback import digest
from check_scale import Session, command, metadata, require

# Change just the five-digit label at 10% depth, then vary its position.
TRIALS=((0,"48317"),(10,"48317"),(10,"92654"),(50,"48317"),(90,"48317"))
ADDITIONAL=((0,"92654"),(50,"92654"),(90,"92654"))
LIMIT=12
LENGTH=8192-LIMIT+1


def prompts(tok, text, trials=TRIALS):
    def ids(s):
        return tok.encode(s,add_special_tokens=False).ids
    start=ids("<|im_start|>user\nRead the following notes and answer the question at the end.\n\n")
    end=ids("\n\nWhat is the archive number of the indigo lighthouse? "
            "Reply with the five digits only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    filler=ids(text)[:LENGTH]
    require(len(filler)==LENGTH and all(n not in tok.decode(filler) for _,n in trials),
            "need at least 8181 unrelated tokens")
    for depth,number in trials:
        fact=ids(f"\n\nThe archive number of the indigo lighthouse is {number}.\n\n")
        n=LENGTH-len(start)-len(fact)-len(end) if depth else 0
        at=n*depth//100
        prompt=start+filler[:at]+fact+filler[at:n]+end
        require(tok.decode(prompt).count(number)==1,"non-unique label")
        yield depth,number,prompt


def prompt_hash(prompt):
    return hashlib.sha256(struct.pack(f"<{len(prompt)}I",*prompt)).hexdigest()


def reference(pkg,source,checkpoint,trace,trials=TRIALS):
    """Replay only exact-match failures in a separate offline FP32 model."""
    import torch
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    meta=metadata(pkg)
    require(all(digest(checkpoint/k)==v for k,v in meta["source"].items()),"checkpoint mismatch")
    tok=Tokenizer.from_file(str(checkpoint/"tokenizer.json"))
    data=list(prompts(tok,source.read_text()[:50000],trials))
    lines=trace.read_text().splitlines()
    require("Suite exit=0" in lines,"incomplete guest run")
    rows=[json.loads(line) for line in lines if line.startswith("{")]
    torch.set_num_threads(4)
    model=AutoModelForCausalLM.from_pretrained(str(checkpoint),local_files_only=True,
        trust_remote_code=False,dtype=torch.float32,attn_implementation="sdpa",use_safetensors=True).eval()
    with torch.inference_mode():
        for (_,number,prompt),row in zip(data,rows,strict=True):
            require(prompt_hash(prompt)==row["sha256"] and row["expected"]==number and
                    row["eos"]==tok.token_to_id("<|im_end|>"),"retrieval input mismatch")
            if row["exact"]:
                continue
            ids=[]
            cache=None
            x=torch.tensor([prompt])
            for _ in range(LIMIT):
                out=model(x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                token=int(out.logits[0,-1].argmax())
                ids.append(token)
                if token==row["eos"]:
                    break
                cache=out.past_key_values
                x=torch.tensor([[token]])
            print(json.dumps(dict(sha256=row["sha256"],ids=ids,agrees=ids==row["ids"])),flush=True)


def run(pkg,source,trials=TRIALS):
    from tokenizers import Tokenizer
    meta=metadata(pkg)
    index=json.loads((pkg/"aios.json").read_text())
    require(index["kind"]=="session" and meta["capacity"]==8192 and
            all(digest(pkg/k)==index["files"][k] for k in
                ("vm/disk.img","vm/engine.o","tokenizer.json","guest.json")),"8K guest identity")
    tok=Tokenizer.from_file(str(pkg/"tokenizer.json"))
    eos=tok.token_to_id("<|im_end|>")
    require(eos is not None,"expected Qwen chat tokenizer")
    data=list(prompts(tok,source.read_text()[:50000],trials))
    cmd=command(pkg/"vm/disk.img",pkg/"data.bin",4,accel="kvm",cpu="host",
                memory_mib=index["profile"]["memory_mib"])
    with Session(cmd) as vm:
        vm.start(4)
        for depth,number,prompt in data:
            row=vm.request(prompt,LIMIT,eos=eos)
            answer=tok.decode(row["ids"],skip_special_tokens=False).removesuffix("<|im_end|>").strip()
            sha=prompt_hash(prompt)
            print(json.dumps(dict(depth=depth,length=len(prompt),expected=number,answer=answer,
                                  exact=answer==number,ids=row["ids"],eos=eos,sha256=sha,
                                  engine=index["files"]["vm/engine.o"])),flush=True)
        vm.finish()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("package",type=Path)
    cli.add_argument("text",type=Path)
    cli.add_argument("--reference",type=Path,nargs=2,metavar=("CHECKPOINT","GUEST_TRACE"))
    cli.add_argument("--additional",action="store_true",help="test the second label at remaining depths")
    args=cli.parse_args()
    trials=ADDITIONAL if args.additional else TRIALS
    if args.reference:
        reference(args.package,args.text,*args.reference,trials=trials)
    else:
        run(args.package,args.text,trials)
