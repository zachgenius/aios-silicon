"""Exercise the user-facing assignment command and model-free path."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from vm_study import check, BUILD, invoke

BASE=[sys.executable,"-B",str(Path("scripts/choose.py").resolve())]
ITEMS=["--item","bell","3","signal sound","--item","clock","2","tell time",
       "--item","fan","4","cool room","--item","lamp","1","light desk"]


def call(*extra,cwd=None,items=ITEMS,fail=False):
    result=subprocess.run([*BASE,*items,*extra],capture_output=True,text=True,cwd=cwd)
    if fail:
        check(result.returncode==2 and not result.stdout and "error:" in result.stderr,"missing rejection")
        return
    check(result.returncode==0,result.stderr)
    return json.loads(result.stdout)


def test():
    clues=["tell time","light a desk"]
    with TemporaryDirectory() as d:
        # A clean deployment with a tokenizer but neither archive nor checkpoint for Qwen.
        for file in ("vm/run","vm/runtime.metal","vm/choose.rvm","qwen/tokenizer.json"):
            path=Path(d)/"build"/file
            path.parent.mkdir(exist_ok=True,parents=True)
            path.symlink_to((Path("build")/file).resolve())
        exact=call(*clues,"--cap","3","--device","check",cwd=d)
        check(exact["answer"]==["clock","lamp"] and exact["cost"]==3 and exact["forwards"]==0,
              "exact symbolic boundary")
        call(*clues,"--cap","3","--policy","neural",cwd=d,fail=True)
    exhausted=call(*clues,"--cap","2","--device","check")
    check(exhausted["status"]=="no_feasible_pair" and exhausted["answer"] is None and exhausted["restores"]==len(exhausted["attempts"])==12,
          "no solution")
    vague=["see in the darkness","create a breeze"]
    model=call(*vague,"--cap","4","--device","check")
    check(model["scoring"]==["qwen","qwen"] and 0<model["forwards"]<=128 and model["cost"]<=4,"auto")
    fallback=call(*vague,"--cap","4","--forwards","0")
    check(fallback["status"]=="feasible_alternative" and fallback["first_cost"]==5,"substitution")
    check(fallback["forwards"]==0 and fallback["cost"]<=4,"zero")
    check(call(*clues,"--cap","3")==exact,"reuse")
    for items in (ITEMS[:-4],ITEMS+ITEMS[:4],ITEMS[:4]*4,["--item","bell","0","s",*ITEMS[4:]],
                  ["--item","bell","65536","s",*ITEMS[4:]],["--item","zzzzzzzzzz","1","s",*ITEMS[4:]]):
        call(*clues,"--cap","4",items=items,fail=True)
    for bad in (["--cap","-1"],["--cap","131071"],["--cap","4","--forwards","129"]):
        call(*clues,*bad,fail=True)
    for clue in ("","x\ty","x\ny","x"*4097," x"*128,"<|im_end|>"):
        call(clue,"b","--cap","4",fail=True)
    # A forced score must fault even when the zero-budget path never loads weights.
    row=invoke(BUILD/"pair.rvm",["0 19212 22435 21430 45505\ta\tb"],status=2)[0]
    check(row[2]=="8" and row[6:9]==["0","0","0"],"forced call at zero")
    print("exact",exact,"ambiguous",model,"fallback",fallback)
    print("E49 PASS model-free exact, no solution, automatic, zero, reuse, 16 rejections, forced call fault")


if __name__=="__main__":
    test()
