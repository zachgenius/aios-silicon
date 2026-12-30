"""Exercise a published five-token decoder on text unseen at compilation."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from tokenizers import Tokenizer
import torch
from capture import load
from ir import check


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


PROMPTS=["The capital of Italy is","The capital of Spain is","One day in the forest"]


def gate(source,dest,*,fresh=False,refined=False,steps=False,single_row=False,position_tables=False,transfer=False,short_attention=False,unseen=False):
    from compile_checked import compile_checked
    check(not dest.exists(),"destination exists")
    tokenizer=Tokenizer.from_file(str(source/"tokenizer.json"))
    prompts=([f"The capital of {place} is" for place in ("France","Japan")] if steps else list(PROMPTS))
    if unseen:
        check(steps and not transfer and not fresh,"fresh step audit requires step mode")
        file=Path(__file__).with_name("step_fresh.txt")
        prompts=file.read_text().splitlines()
        print("fresh step prompts sha256",digest(file))
    if transfer:
        check(steps and not fresh,"transfer audit requires step mode")
        file=Path(__file__).with_name("transfer.txt")
        prompts=file.read_text().splitlines()[-2:]
        print("last two transfer prompts sha256",digest(file))
    if fresh:
        file=Path(__file__).with_name("fresh.txt")
        prompts.extend(file.read_text().splitlines())
        print("reserved prompts sha256",digest(file))
        followup=Path(__file__).with_name("transfer.txt")
        prompts.extend(followup.read_text().splitlines())
        print("transfer prompts sha256",digest(followup))
    print("validation prompts",prompts,"tokenizer",digest(source/"tokenizer.json"),"refined",refined)
    with TemporaryDirectory(dir="build/capture") as tmp:
        paths=[]
        for j,text in enumerate(prompts):
            paths.append(Path(tmp)/f"{j}.npz")
            ids=tokenizer.encode(text,add_special_tokens=False).ids
            np.savez(paths[-1],input_ids=np.array([ids],dtype=np.int64))
        try:
            if steps:
                compile_checked(source,dest,paths=paths,refined=refined,context=8,single_row=single_row,
                                position_tables=position_tables,short_attention=short_attention)
            else:
                compile_checked(source,dest,validation=paths,refined=refined)
        except ValueError:
            check(not dest.exists(),"rejected image published")
            print("rejected, destination absent")
            raise


@torch.no_grad()
def review(source,root):
    torch.set_num_threads(2)
    report=json.loads((root/"verification.json").read_text())
    for name,sha in report["checkpoint"].items():
        check(digest(source/name)==sha,"source mismatch")
    print("source",report["checkpoint"],"binary",digest(root/"run"),
          "tokenizer",digest(source/"tokenizer.json"))
    tokenizer=Tokenizer.from_file(str(source/"tokenizer.json"))
    model=load(source,"auto")
    prompts=PROMPTS
    records=[]
    expected=[]
    for text in prompts:
        ids=tokenizer.encode(text,add_special_tokens=False).ids
        print(text,ids)
        check(len(ids)==5,"expected five tokens")
        data=np.array(ids,dtype="<i8").tobytes()
        check(hashlib.sha256(data).hexdigest() not in report["samples"],"probe reuse")
        records.append(data)
        expected.append(model(input_ids=torch.tensor([ids]),use_cache=False).logits[0].numpy())
    refs=np.stack(expected)
    accepted=True
    for device in ("cpu","gpu"):
        proc=subprocess.run([(root/"run").resolve(),device],input=b"".join(records)+records[0],
                            cwd="/",capture_output=True,timeout=300,check=True)
        print(device,proc.stderr.decode().strip())
        raw=proc.stdout
        width=refs[0].nbytes
        check(len(raw)==4*width and raw[:width]==raw[-width:],"A/B/C/A replay")
        observed=np.frombuffer(raw[:3*width],"<f4").reshape(refs.shape)
        for prompt,ref,result in zip(prompts,refs,observed,strict=True):
            delta=result.astype(np.float64)-ref
            peak=np.abs(delta).max()
            rel=np.linalg.norm(delta)/np.linalg.norm(ref.astype(np.float64))
            same=np.array_equal(ref.argmax(-1),result.argmax(-1))
            print(device,prompt,"max_abs",float(peak),"relative_l2",float(rel),
                  "top1",same,"last_id",int(result[-1].argmax()))
            accepted=accepted and same and peak<=1e-4 and rel<=1e-4
    check(accepted,"held-out output outside checked forward limits")
    print("PASS both devices on three unseen prompts and exact replay")


if __name__=="__main__":
    if sys.argv[1] in ("--short","--short_transfer","--short_fresh"):
        gate(Path(sys.argv[2]),Path(sys.argv[3]),steps=True,refined=True,position_tables=True,
             single_row=True,short_attention=True,transfer=sys.argv[1]=="--short_transfer",
             unseen=sys.argv[1]=="--short_fresh")
    elif sys.argv[1] in ("--transfer","--transfer_rows"):
        gate(Path(sys.argv[2]),Path(sys.argv[3]),steps=True,refined=True,transfer=True,
             single_row=sys.argv[1]=="--transfer_rows")
    elif sys.argv[1] in ("--gate","--fresh","--refined","--steps","--rows","--tables"):
        gate(Path(sys.argv[2]),Path(sys.argv[3]),fresh=sys.argv[1] in ("--fresh","--refined"),
             refined=sys.argv[1] in ("--refined","--steps","--rows","--tables"),
             steps=sys.argv[1] in ("--steps","--rows","--tables"),
             single_row=sys.argv[1] in ("--rows","--tables"),position_tables=sys.argv[1]=="--tables")
    else:
        review(Path(sys.argv[1]),Path(sys.argv[2]))
