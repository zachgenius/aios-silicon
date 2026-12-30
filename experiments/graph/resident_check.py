"""E332. Check the private-state runner against explicit feedback without site packages."""
import array
from hashlib import sha256
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

ROOT = Path("build/capture")
ORDER = ((0,0),(1,0),(0,1),(1,1),(0,0),(1,2),(0,1),(1,0),(1,1))


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def split(blob,outputs):
    pos = 0
    for v in outputs:
        end = pos+v["bytes"]
        yield v,blob[pos:end]
        pos = end
    check(pos==len(blob),"response size")


def baseline(root,meta,spec,examples):
    rows = []
    states = [{},{}]
    size = sum(v["bytes"] for v in spec["outputs"])
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen([root/"run","gpu"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,cwd="/")
        try:
            for stream,pos in ORDER:
                if not pos:
                    states[stream].clear()
                incoming = dict(states[stream],**examples[stream,pos])
                for v in meta["inputs"]:
                    name = v["name"]
                    check(name in incoming or not pos and name[2:] in spec["links"],"missing feedback")
                    p.stdin.write(incoming.get(name,bytes(v["bytes"])))
                p.stdin.flush()
                blob = p.stdout.read(size)
                check(len(blob)==size,"baseline")
                fields = {v["name"]:value for v,value in split(blob,spec["outputs"])}
                for name,key in spec["links"].items():
                    states[stream]["0/"+name] = fields[f"{spec['steps']-1}/{key}"]
                rows.append(blob)
            p.stdin.close()
            check(not p.stdout.read(1) and p.wait(timeout=30)==0,"baseline exit")
            log.seek(0)
            check(b"GPU Apple M3 Max" in log.read(),"control GPU")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            p.stdin.close()
            p.stdout.close()
    for j,key in enumerate(ORDER):
        check(rows[j]==rows[ORDER.index(key)],"control reset")
    return rows


def run(name):
    root = Path((ROOT/("resident-"+name)).read_text().strip()).resolve()
    spec = json.loads((root/"resident.json").read_text())
    meta = json.loads((root/"manifest.json").read_text())
    exe = root/"resident"
    print(name,"host",sha256(exe.read_bytes()).hexdigest(),"image",meta["weights_sha256"])
    check(spec["steps"]==3 and len(spec["links"])==3,"state coverage")
    for i,hashcode in enumerate(meta["archives"]):
        check(sha256((root/f"op{i}.archive").read_bytes()).hexdigest()==hashcode,"archive")
    rng = random.Random(332)
    examples = {key:{v["name"]:array.array("f",(rng.gauss(0,.09) for _ in range(v["bytes"]//4))).tobytes()
                     for v in spec["inputs"]} for key in sorted(set(ORDER))}
    expected = baseline(root,meta,spec,examples)
    visible = [b"".join(x for v,x in split(row,spec["outputs"]) if not v["state"]) for row in expected]
    check(len(set(visible))==len(examples),"visible diversity")
    payload = lambda key:b"".join(examples[key].values())
    header = lambda stream,reset:struct.pack("<II",stream,reset)
    wire = b"".join(header(r,int(t==0))+payload((r,t)) for r,t in ORDER)
    for mode,rows in (("run",visible),("observe",expected)):
        p = subprocess.run([exe,mode],cwd="/",input=wire,capture_output=True,timeout=150)
        count = len(ORDER)
        wanted = b"".join(rows)
        report = p.stderr.decode()
        print(report.strip())
        copied = len(wanted)-sum(map(len,visible))
        banks = 2 if mode=="run" else spec["steps"]+1
        check(p.returncode==0 and p.stdout==wanted,"interleaved bytes "+name+" "+mode)
        check(f"banks={banks} private_bytes={banks*2*spec['stride']}" in report and
              f"commands={count} waits={count} state_readback={copied}" in report,"accounting")
        print(mode,"response bytes",len(wanted),"sha256",sha256(wanted).hexdigest())
    if name=="olmo":
        fresh = header(0,1)+payload((0,0))
        resume = header(0,0)+payload((0,0))
        cases = [(header(2,1),"stream or reset",0),(header(0,2),"stream or reset",0),
                 (resume,"stream or reset",0),(fresh[:-1],"truncated input",0),
                 (fresh+header(1,0),"stream or reset",1),(fresh+resume*21,"position limit",21),
                 (fresh*65,"record or command limit",64)]
        for data,message,jobs in cases:
            p = subprocess.run([exe,"run"],input=data,capture_output=True,timeout=60,cwd="/")
            check(p.returncode==1 and message.encode() in p.stderr and len(p.stdout)==jobs*len(visible[0]),message)
        print("rejected",len(cases),"invalid requests including stream isolation and both caps")


if __name__=="__main__":
    check(sys.flags.no_site and sys.flags.isolated and sys.byteorder=="little","use python3 -I -S")
    for case in ("olmo","qwen"):
        run(case)
    print("PASS interleaved private state, all observed and public outputs, independent resets and zero normal readback")
