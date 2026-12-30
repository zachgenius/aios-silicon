"""E316. Generate fixed branch tapes with the existing native worker. No generated code runs."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time

from tokenizers import Tokenizer

ALPHABET = "aB -_."
DOMAIN = tuple("".join(x) for n in range(4) for x in itertools.product(ALPHABET,repeat=n))
EXAMPLES = (" a "," B-","_a.",".B ","a B","-a_","._-","   ","--B","a..","_ B","- a")
SEEDS = (".strip",".lower",".upper",".replace")
# The specification is compiled independently of the candidate interpreter.
# 'trim' deletes outside spaces. Each tuple is a simultaneous character map.
TASKS = (
    ("trim","small"), ("trim","caps"), ((" ","_"),"small"), (("-","_"),"caps"),
    ("trim",(".","-")), ("trim","small",(" ","-")), ("trim","caps",("_"," ")),
    ("trim",("-"," "), "small"), ("trim",(" ",""),"caps"), ((".",""),("_","-")),
    ("small",("-","_"),(".","_")), ("caps",(" ","_"),("-","_")),
    ("trim","small",(".",""),("-","_")), ("trim","caps",("_","-"),(" ","-")),
    (("_"," "), "trim","small"), (("-"," "), "trim","caps",(" ",".")),
)
TOKENIZER = Path("models/qwen3/tokenizer.json")
WORKER = "eab5236a61bc943ddd9eaaef96ec461928ef5710c94197a3b2fa85fe4817aad3"
WEIGHTS = "8e6cd5257cf4b9d670cc1f08a0adcc2b2db28e33ead8c0caa6c616168f86af2f"


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tokenizer():
    check(sha(TOKENIZER.read_bytes())=="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4","tokenizer")
    return Tokenizer.from_file(str(TOKENIZER))


def target(task,s):
    for op in task:
        if op=="trim":
            s = re.sub(r"^ +| +$","",s)
        else:
            a,b = {"small":("B","b"), "caps":("a","A")}.get(op,op)
            s = "".join(b if ch==a else ch for ch in s)
    return s


def request(t,task):
    examples = "".join(f"    {s!r} -> {target(task,s)!r}\n" for s in EXAMPLES)
    text = ('def clean(s: str) -> str:\n    """Transform the input as in these examples.\n'
            +examples+'    Use only chained strip(), lower(), upper(), replace(old, new).\n'
            '    Replace one separator at a time. End the return statement with a newline.\n'
            '    """\n    return s')
    ids = t.encode(text,add_special_tokens=False).ids
    # A leading Python comment fills the existing worker's single 256-row tile.
    padding = t.encode("#"+" example"*256,add_special_tokens=False).ids
    check(0<len(ids)<255,"request width")
    prompt = padding[:255-len(ids)]+t.encode("\n").ids+ids
    seeds = [t.token_to_id(x) for x in SEEDS]
    check(len(prompt)==256 and all(v is not None and t.decode([v])==name
          for v,name in zip(seeds,SEEDS)),"branch inputs")
    return struct.pack("<263I",256,4,16,*prompt,*seeds)


def capture():
    root = Path(Path("build/isa/branch-trial").read_text().strip())
    exe = root/"branch"
    check(sha(exe.read_bytes())==WORKER and
          json.loads((root/"manifest.json").read_text())["weights_sha256"]==WEIGHTS,"native image")
    t = tokenizer()
    print("native",WORKER,WEIGHTS,"seeds",*SEEDS)
    env = dict(os.environ,AIOS_KV_SLICE="512",AIOS_TILE="square",AIOS_REDUCTION="native",
               AIOS_PREFILL_GROUP="1",AIOS_SEGMENT="16",AIOS_TAIL="auto")
    for i,task in enumerate(TASKS):
        wire = request(t,task)
        start = time.perf_counter()
        p = subprocess.run([exe,root,"memory"],input=wire,env=env,capture_output=True,timeout=90)
        wall = (time.perf_counter()-start)*1000
        log = p.stderr.decode()
        check(p.returncode==0 and "Apple M3 Max" in log and "policy=native" in log,log[-700:])
        fields = p.stdout.decode().split()
        check(fields[:4]==["trial","0","4","2"] and len(fields)==71,"one grouped expansion")
        prime, = [line for line in log.splitlines() if line.startswith("prime 256 ")]
        memory, = [line for line in log.splitlines() if line.startswith("bytes ")]
        print("request",i,sha(wire),"process_ms",round(wall,4))
        print(prime)
        print(memory)
        print(" ".join(fields))
    print("PASS 16 isolated native requests with four branches and 64 generated rows each")


if __name__=="__main__":
    capture()
