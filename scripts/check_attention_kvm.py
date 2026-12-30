"""Compare trusted full and blocked attention guest images sharing one weight file."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"/"baremetal"))
from compare import require
from session_vm import Session, command, NONE


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def paired(standard,blocked,firmware,fused=False,short_repeats=None,register=False,reverse=False,shared=False,peak=None):
    weights = blocked/"data.bin"
    digest = sha(weights)
    memory = capacity = None
    modes = ("blocked","fused") if fused else ("standard","blocked")
    if register:
        modes=("fused","fused")
    if shared:
        modes=("fused","shared")
    if peak:
        modes=("shared","shared")
    disks = []
    for i,p in enumerate((standard,blocked)):
        manifest = json.loads((p/"aios.json").read_text())
        meta = json.loads((p/"guest.json").read_text())
        disk = sha(p/"vm/disk.img")
        require(manifest["kind"]=="session" and manifest["isa"]=="avx512f"
                and manifest["files"]["vm/disk.img"]==disk
                and manifest["files"]["guest.json"]==sha(p/"guest.json")
                and digest==manifest["files"]["data.bin"]==meta["files"]["data.bin"]
                and meta["vocab"]>=30000 and meta["capacity"] in ((128,2048) if fused or register or shared else (2048,)) and meta["prompt_tile"]==32
                and meta.get("attention","standard")==modes[i]
                and meta.get("projection","standard")==("register" if shared or peak or (register and i) else "standard"),
                "unexpected image or weights")
        require("attention_rows" not in manifest["profile"].get("kernels",{}),
                "compare the four-row kernel with check_rows.py --guest")
        if peak:
            require(manifest["profile"].get("kernels",{}).get("attention_peak","scalar")
                    ==(peak if i else "scalar"),"unexpected peak profile")
            if i:
                require(meta["program"]==program and meta["source"]==source and disk!=disks[0],
                        "peak comparison requires the same graph and distinct images")
            program,source=meta["program"],meta["source"]
        ram = manifest["profile"]["memory_mib"]
        require(memory in (None,ram),"different RAM")
        require(capacity in (None,meta["capacity"]),"different capacity")
        capacity = meta["capacity"]
        memory = ram
        disks.append(disk)
    detail = {}
    if peak:
        detail["peak"]=["scalar",peak]
    if shared or peak:
        detail["projections"]=["register","register"]
    if register:
        detail["projections"]=["standard","register"]
    run_pair(standard,blocked,firmware,memory,capacity,disks,digest,modes,detail,short_repeats,reverse)


def run_pair(standard,blocked,firmware,memory,capacity,disks,digest,modes,detail,short_repeats=None,reverse=False):
    """Use the shared weight file unless the layouts differ."""
    prefix = [1+(331*i+650)%30000 for i in range(2048)]
    cases = [(1,8),(32,1),(128,1)]
    if capacity==2048 and not short_repeats:
        cases.extend([(512,1),(2048,1)])
    gold = None
    samples = [[],[]]
    repeats = [[],[]]
    order = (1,0,0,1) if reverse else (0,1,1,0)
    for i in order:
        pkg = (standard,blocked)[i]
        weights=(pkg if "layouts" in detail else blocked)/"data.bin"
        with Session(command(pkg/"vm/disk.img",weights,4,accel="kvm",cpu="host",
                             firmware=firmware,memory_mib=memory)) as vm:
            require("avx512f" in vm.start(4),"CPU profile")
            vm.request(prefix[:8],1)
            rows = [vm.request(prefix[:n],k) for n,k in cases]
            outputs = [(row["ids"],row["checksum"]) for row in rows]
            if gold is None:
                gold = outputs
            require(outputs==gold,"guest ID or final score disagreement")
            if short_repeats:
                # Use the first identical panel as a warmup on each boot.
                batch = []
                for _ in range(short_repeats):
                    trial = [vm.request(prefix[:n],k) for n,k in cases]
                    require([(r["ids"],r["checksum"]) for r in trial]==gold,"short replay drift")
                    batch.append([r["ticks"] for r in trial])
                repeats[i].append(batch)
            token = rows[1]["ids"][0]
            require(vm.request(prefix[:32],8,token)["ids"]==[token],"EOS")
            require(b"AIOS REJECT 1" in vm.send(f"1 65 {NONE} 1"),"output limit")
            vm.request(prefix[:min(128,capacity-63)],64,cancel=True)
            replay = vm.request(prefix[:32],1)
            require((replay["ids"],replay["checksum"])==gold[1],"replay after cancellation")
            vm.finish()
        samples[i].append(list(map(median,zip(*batch))) if short_repeats else [r["ticks"] for r in rows])
        print("checked",i,samples[i][-1],flush=True)
    times = [list(map(median,zip(*pair))) for pair in samples]
    if short_repeats:
        detail["short_ticks"]=repeats
    if reverse:
        detail["order"]=order
    print(json.dumps(dict(**detail,modes=modes,capacity=capacity,cases=cases,memory_mib=memory,weights=digest,disks=disks,
                          ticks=samples,speedup=[a/b for a,b in zip(*times)],
                          ids_checksums=gold,eos=True,cancel=True,limit=True,replay=True)))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("standard",type=Path)
    cli.add_argument("blocked",type=Path)
    cli.add_argument("--firmware",type=Path)
    choice=cli.add_mutually_exclusive_group()
    choice.add_argument("--peak",choices=("avx512","avx512-asm"),help="compare scalar and target-selected peaks")
    choice.add_argument("--shared",action="store_true",help="compare fused and shared attention with register projections")
    choice.add_argument("--register",action="store_true",help="compare v0.9 and register projections with fused attention")
    choice.add_argument("--fused",action="store_true",help="compare blocked then fused at 128 or 2048")
    cli.add_argument("--short-repeats",type=int,choices=range(1,10),help="repeat short panels per boot after a full short warmup")
    cli.add_argument("--reverse",action="store_true",help="boot candidate first and last")
    args = cli.parse_args()
    paired(args.standard,args.blocked,args.firmware,args.fused,args.short_repeats,args.register,args.reverse,args.shared,args.peak)
