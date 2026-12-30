"""Boot a single q35 image and compare native text and raw frames with token oracles."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from tokenizers import Tokenizer

from runtime_rebuild import ROOT,require
from machine_image import inspect,embedded_tokenizer
from session_vm import command,Session
from test_search import review


def test(image,control):
    info = inspect(image)
    meta = info["model"]
    require(info["guest_text"]["source"]==meta["files"]["tokenizer.json"],"guest codec")
    oracle = Tokenizer.from_str(embedded_tokenizer(image,info).decode())
    cmd = command(image,None,4,accel="kvm",cpu="host",memory_mib=info["profile"]["memory_mib"])
    prompts = ["The capital of Italy is","Hello 42","we're","🌕","é", "我们去北京",
               "π  Ⅷtest","<|im_start|>user\nHello<|im_end|>","x"*64]
    records = []
    def compare(vm,prompt,limit=3):
        data = prompt.encode()
        ids = oracle.encode(prompt,add_special_tokens=False).ids
        raw = vm.request(ids,limit)
        text = vm.text(data,limit)
        require(raw["ids"]==text["ids"] and raw["checksum"]==text["checksum"] and
                text["data"].decode(errors="replace")==oracle.decode(raw["ids"],skip_special_tokens=False),
                ("frame mismatch",prompt,raw,text))
        return dict(input_bytes=len(data),input_ids=len(ids),ids=raw["ids"],checksum=raw["checksum"])
    with Session(cmd) as vm:
        vm.start(4)
        for prompt in prompts:
            records.append(compare(vm,prompt))
        a = prompts[0].encode()
        stop = records[0]["ids"][0]
        require(vm.text(a,8,stop)["ids"]==[stop],"guest EOS")
        require(vm.text(a,8,cancel=True) is None,"cancel")
        for invalid in ("2147483649 3 0 128","2147483649 3 0 192","2147483649 3 0 256",
                        "2147483713 3 0"+" 97"*65,"2147483650 3 0 97"):
            log=vm.send(invalid)
            require(b"AIOS REJECT" in log and b"AIOS TEXT" not in log and b"AIOS IDS" not in log,"invalid prompt")
        require(compare(vm,prompts[0])==records[0],"recovered")
        plan = info["search"]
        question = "Choose three digits from 0, 1, 2."
        data = question.encode()
        prefix = oracle.encode(question,add_special_tokens=False).ids
        require(plan["tokens"]==oracle.encode("012",add_special_tokens=False).ids,"symbol binding")
        searches = []
        for goal in (14,11):
            raw = vm.solve(prefix,goal,plan)
            guest = vm.solve(data,goal,plan,text=True)
            if raw["ids"]:
                require(guest.pop("text")==oracle.decode(raw["ids"],skip_special_tokens=False),"witness")
            require(guest==raw,"search result or work mismatch")
            searches.append(dict(goal=goal,**guest))
        require(vm.count==31,"request count")
        require(vm.text(a,3)["ids"]==records[0]["ids"],"final request")
        vm.finish()
    # Run the existing independent 27-leaf reference and every goal in another boot.
    full = review(image,control,text=question,tokenizer=oracle)
    require(all(any(all(r[k]==v for k,v in row.items()) for r in full["records"]) for row in searches),
            "independent verifier")
    def cli(*flags):
        return subprocess.check_output([sys.executable,"-BS",ROOT/"aios","session",image,
            "--accel","kvm","--cores","4",*flags],text=True,input=prompts[0]+"\n",timeout=180)
    completion = cli("--tokens","3")
    require(completion==oracle.decode(records[0]["ids"],skip_special_tokens=False)+"\n","CLI")
    answer = json.loads(cli("--goal","14"))
    require(answer["status"]=="verified" and answer["text"]==oracle.decode(answer["ids"]),"CLI search")
    print(json.dumps(dict(efi=info["efi"],engine=info["engine"],weights=meta["files"]["data.bin"],
                          codec=info["guest_text"],cases=records,frames=32,rejected=5,
                          cancellation=True,eos=True,search=searches,goals=len(full["records"]),
                          cli=completion.strip(),witness=answer,prefix=prefix,plan=plan,records=full["records"])))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("image",type=Path)
    cli.add_argument("control",type=Path)
    args = cli.parse_args()
    test(args.image,args.control)
