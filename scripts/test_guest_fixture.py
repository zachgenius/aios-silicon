"""Boot guest BPE on a 32-entry fixture with no tokenizer dependency or download."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from runtime_rebuild import ROOT, digest, require, reference
from session_vm import command, Session
from test_cli import package, call
from test_machine import flip
from machine_image import inspect


def install(pkg, tokenizer):
    (pkg/"tokenizer.json").write_text(json.dumps(tokenizer))
    for name in ("guest.json","aios.json"):
        index = json.loads((pkg/name).read_bytes())
        for key in index["files"]:
            index["files"][key] = digest(pkg/key)
        (pkg/name).write_text(json.dumps(index))


def exercise(tmp):
    pkg,image = tmp/"fixture",tmp/"text.img"
    package(pkg,parallel=True)
    vocab = ["<e>",*"ABCDEFGHIJKLMNOPQRSTUVWXYZ","a","b","ab","c","d"]
    special = dict(id=0,content="<e>",single_word=False,lstrip=False,rstrip=False,normalized=False,special=True)
    byte = dict(type="ByteLevel",add_prefix_space=False,trim_offsets=True,use_regex=True)
    tok = dict(normalizer=None,post_processor=None,added_tokens=[special],
               pre_tokenizer=dict(type="Sequence",pretokenizers=[dict(type="Digits",individual_digits=True),byte]),
               decoder=dict(byte,add_prefix_space=True),
               model=dict(type="BPE",vocab={t:i for i,t in enumerate(vocab)},merges=["a b"]))
    args = ["compile",pkg,"--target","q35","--guest-text","-o",image]
    call(*args,reject="requires --machine")
    args.append("--machine")
    call(*args,reject="missing tokenizer model")
    for bad,reason in [(dict(tok,padding={}),"padding"),(dict(tok,normalizer={}),"splitting"),
                       (dict(tok,model=dict(tok["model"],merges=["a b"]*2)),"duplicate")]:
        install(pkg,bad)
        call(*args,reject=reason)
        require(not image.exists(),"partial image")
    install(pkg,tok)
    plan = tmp/"symbols.json"
    symbols = dict(symbols=["A","B","C"],values=[0,1,2],coefficients=[2,4,8],max_nodes=64)
    for fields,reason in [({"tokens":[1,2,3]},"no numeric tokens"),
                          ({"symbols":["A","X","A"]},"search tokens"),
                          ({"symbols":["ab","C","A"]},"single printable"),
                          ({"symbols":["A","B","x"]},"missing search symbol")]:
        plan.write_text(json.dumps(dict(symbols,**fields)))
        call(*args,"--search-plan",plan,reject=reason)
        require(not image.exists(),"partial search image")
    plan.write_text(json.dumps(symbols))
    call(*[a for a in args if a!="--guest-text"],"--search-plan",plan,reject="requires --guest-text")
    call(*args)
    require(inspect(image)["guest_text"]["source"]==digest(pkg/"tokenizer.json"),"wrong source")
    call("session",image,"--goal",14,reject="search plan")
    def decode(ids):
        return "".join(vocab[t] for t in ids)
    with Session(command(image,None,2)) as vm:
        vm.start(2)
        for text,ids in [(b"abC",[29,3]),(b"<e>ab",[0,29]),(b"ab"*16,[29]*16)]:
            raw = vm.request(ids,1)
            reply = vm.text(text,1)
            require(reply["ids"]==raw["ids"]==reference(ids,1)[0] and
                    reply["checksum"]==raw["checksum"] and reply["data"].decode()==decode(raw["ids"]),"BPE")
        for data in (b"A"*17,b"ab"*17,b"x",b"\xf0\x9f",b"\x04"):
            try:
                vm.text(data,1)
            except ValueError as error:
                require("guest rejected" in str(error),"wrong rejection")
            else:
                raise ValueError("invalid text accepted")
        require(vm.text(b"abC",2)["ids"]==reference([29,3],2)[0],"recovery")
        vm.finish()
    run = subprocess.run([sys.executable,"-BS",ROOT/"aios","session",image,"--tokens","2"],
                         text=True,input="x\nabC\n",capture_output=True,check=True,timeout=120)
    require("rejected:" in run.stderr and run.stdout==decode(reference([29,3],2)[0])+"\n","CLI restart")
    # Corrupt a byte inside the EFI partition and check the image before boot.
    flip(image,2<<20)
    call("inspect",image,reject="checksum")
    symbolic = tmp/"symbols.img"
    call(*[symbolic if a==image else a for a in args],"--search-plan",plan)
    resolved = inspect(symbolic)["search"]
    require(resolved["tokens"]==[1,2,3],"plan binding")
    with Session(command(symbolic,None,2)) as vm:
        vm.start(2)
        actual = vm.solve(b"abC",14,resolved,text=True)
        require(actual.pop("text")=="BBB" and actual==vm.solve([29,3],14,resolved),"visible witness")
        require(vm.solve(b"abC",11,resolved,text=True)["status"]=="unsat","unsat")
        vm.finish()
    print("PASS q35 guest text, symbolic search, unsupported settings, merge, special, context, recovery, CLI, integrity")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as root:
        exercise(Path(root))
