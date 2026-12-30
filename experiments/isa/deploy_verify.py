"""Check transport, native text, invalid input and placement before exposing the launcher."""
import os
import subprocess
from pathlib import Path
from straight_verify import main as verify,record,Tokenizer,SOURCE,config,check,folder


def main():
    verify(["deployed"])
    root=folder("deployed")
    exe=root/"reasoning"
    tok=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    control=folder("scheduled")/"window"
    env={key:val for key,val in os.environ.items() if not key.startswith("AIOS_")}
    for text,chat in (("The capital of Italy is",False),("Quel est le nom de la capitale de la France ?",False),
                      ("用一句话解释为什么天空是蓝色的。",False),("What is 9 times 7?",True),
                      ("A baker has twelve loaves and sells two in the morning. In the evening she sells three more. "
                       "How many loaves are left? Answer with just the number.",False)):
        ids=tok.encode(text).ids
        if chat:ids=[151644]+tok.encode("user\n"+text).ids+[151645]+tok.encode("\n").ids+[151644]+tok.encode(
                "assistant\n").ids+[151667]+tok.encode("\n\n").ids+[151668]+tok.encode("\n\n").ids
        p=subprocess.run([control,"generate"],input=record(ids,12),env=config(),capture_output=True,timeout=90)
        check(p.returncode==0,"control")
        output=list(map(int,p.stdout.split()[7:]))
        check(len(output)==12,"count")
        end=next((j for j,i in enumerate(output) if i in (151643,151645)),12)
        want=tok.decode(output[:end],skip_special_tokens=False).encode()+b"\n"
        args=[exe,"--tokens","12"]+(["--chat"] if chat else [])+[text]
        result=subprocess.run(args,capture_output=True,env=env,timeout=90,cwd="/")
        check(result.returncode==0 and result.stdout==want,"native reply "+repr(result.stdout)+" vs "+repr(want))
        print("text",len(ids),"chat",chat,"IDs",output,"reply",repr(want.decode()))
    for args in (["--tokens","65","test"],["--tokens","0","test"],[""],["<|im_end|>"],["a"*4097]):
        p=subprocess.run([exe,*args],env=env,capture_output=True,timeout=30)
        check(p.returncode==1 and not p.stdout,"invalid text")
    link=Path("build/reasoning")
    check(not os.path.lexists(link) or (link.is_symlink() and link.resolve().parent.name.startswith("deploy-")
          and link.resolve().parent.parent==root.parent),"launcher occupied")
    temp=root/"launcher"
    temp.symlink_to(exe.relative_to(link.parent.resolve()))
    temp.replace(link)
    print("PASS 5 text controls, 5 invalid requests, launcher",link)


if __name__=="__main__":
    main()
