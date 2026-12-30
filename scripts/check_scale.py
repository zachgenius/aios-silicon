"""Compare a trusted 2048-position KVM package with linked Linux and llama.cpp."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import select
import subprocess
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"/"baremetal"))
from compare import metadata, require
from session_vm import Session, command

PREFIX = [1+(i*331+650)%30000 for i in range(2048)]
CASES = [([6471],8),(PREFIX[:32],1),(PREFIX[:32],32),
         (PREFIX[:128],1),(PREFIX[:512],1),(PREFIX,1)]
TRIALS = CASES*4


def linux(tool, data, *, mode="--scale", cases=CASES, stdin=None):
    # Stop the fresh-process clock at the first complete line. Calibration
    # follows this line, outside both the startup and inference intervals.
    name = "llama" if tool.name=="peer" else "native"
    started = perf_counter()
    with subprocess.Popen([tool,data,"4",mode], stdin=stdin, stdout=subprocess.PIPE, text=True) as proc:
        try:
            require(select.select([proc.stdout],[],[],180)[0],"first response timeout")
            first = proc.stdout.readline()
            wall = (perf_counter()-started)*1000
            rest, _ = proc.communicate(timeout=900)
        finally:
            if proc.poll() is None:
                proc.kill()
    require(proc.returncode==0, f"{name} exited {proc.returncode}")
    rows, clocks = [], []
    for line in (first+rest).splitlines():
        kind,label,cores,*fields = line.split()
        require(label==name and cores=="4","tool identity")
        if kind=="CAL":
            cycles,ns = map(int,fields)
            require(cycles>0 and ns>0,"invalid TSC")
            clocks.append(cycles/ns)
        else:
            rep,i,ticks,checksum,*ids = map(int,fields)
            require(kind=="TRIAL" and (rep,i)==divmod(len(rows),len(cases)),"trial order")
            row=dict(ticks=ticks,checksum=checksum,ids=ids)
            if mode=="--context":
                require(len(ids)==cases[i][1]+1,"missing split clock or token")
                row["first"]=ids.pop(0)
            rows.append(row)
    require(len(clocks)==1 and first.startswith("TRIAL "),"calibration")
    return rows,wall,clocks[0]


def guest(pkg, memory, firmware, trials=TRIALS):
    cmd = command(pkg/"vm/disk.img",pkg/"data.bin",4,accel="kvm",cpu="host",
                  memory_mib=memory,firmware=firmware)
    started = perf_counter()
    with Session(cmd) as vm:
        require("avx512f" in vm.start(4),"unexpected guest ISA")
        ready = (perf_counter()-started)*1000
        rows = [vm.request(*trials[0])]
        wall = (perf_counter()-started)*1000
        rows.extend(vm.request(*case) for case in trials[1:])
        vm.finish()
    return rows,wall,ready


def summarize(runs,clocks):
    require(set(runs)=={"native","guest","peer"} and len(clocks)==2
            and min(clocks)>0 and max(clocks)/min(clocks)<1.005,"incomplete or unstable clocks")
    base = runs["native"][:len(CASES)]
    require(len(base)==len(CASES) and base[1]["ids"]==base[2]["ids"][:1],"shared first output")
    results = {}
    for name,rows in runs.items():
        require(len(rows)==len(TRIALS),"incomplete run")
        for j,row in enumerate(rows):
            i = j%len(CASES)
            require(row["ticks"]>0 and len(row["ids"])==CASES[i][1],"response size")
            require(row["ids"]==rows[i]["ids"],"unstable greedy result")
            if name!="peer":
                require(row["ids"]==base[i]["ids"] and row["checksum"]==base[i]["checksum"],
                        f"AIOS mismatch {name} {j}")
        samples = [[r["ticks"]/median(clocks)/1e6 for r in rows[i::len(CASES)]]
                   for i in range(len(CASES),2*len(CASES))]
        results[name] = dict(samples_ms=samples,median_ms=list(map(median,samples)),
                             greedy_equal=[r["ids"]==b["ids"] for r,b in zip(rows,base)])
    return results


def measure(pkg,tools,gguf,reverse,firmware):
    info = metadata(pkg)
    manifest = json.loads((pkg/"aios.json").read_text())
    require(info["capacity"]==2048 and info["vocab"]>=30000 and info.get("prompt_tile")==32
            and manifest["kind"]=="session" and manifest["isa"]=="avx512f","scale package")
    for filename in ("vm/disk.img","vm/engine.o","guest.json"):
        with (pkg/filename).open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==manifest["files"][filename],
                    "changed "+filename)
    with gguf.open("rb") as f:
        gguf_hash = hashlib.file_digest(f,"sha256").hexdigest()
    runs,wall,clocks = {},{},[]
    order = ["guest","native","peer"]
    for key in (order[::-1] if reverse else order):
        if key=="guest":
            runs[key],wall[key],ready = guest(pkg,manifest["profile"]["memory_mib"],firmware)
        else:
            runs[key],wall[key],ghz = linux(tools/key,gguf if key=="peer" else pkg/"data.bin")
            clocks.append(ghz)
        print("completed",key,flush=True)
    results = summarize(runs,clocks)
    print(json.dumps(dict(reverse=reverse,tsc_ghz=clocks,guest_ready_ms=ready,
                          first_response_ms=wall,measurements=results,gguf=gguf_hash,
                          weights=info["files"]["data.bin"],engine=manifest["files"]["vm/engine.o"],
                          cases=[f"{len(p)}+{n}" for p,n in CASES],
                          ids={k:[r["ids"] for r in runs[k][:len(CASES)]] for k in ("native","peer")},
                          checksums=[r["checksum"] for r in runs["native"][:len(CASES)]])))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for name in ("package","tools","gguf"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--firmware",type=Path)
    a = parser.parse_args()
    measure(a.package,a.tools,a.gguf,a.reverse,a.firmware)
