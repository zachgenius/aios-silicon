"""E600/601. Capture a bounded Qwen3-0.6B session on a local Linux KVM host."""
import argparse
import json
from pathlib import Path
from compare import require
from review_v03 import PROMPTS
from session_vm import Session, command


def measure(vm, cores):
    intro = vm.start(cores)
    rows = [vm.request(ids,8) for _ in range(5) for ids in PROMPTS]
    first = rows[0]
    eos = vm.request(PROMPTS[0],8,first["ids"][0])
    require(eos["ids"]==first["ids"][:1],"EOS")
    require(b"AIOS REJECT" in vm.send("1 65 4294967295 1234"),"limit")
    require(b"AIOS REJECT" in vm.send("1 1 4294967295 151936"),"bad ID")
    vm.request(PROMPTS[1],64,cancel=True)
    replay = vm.request(PROMPTS[0],8)
    require(all(first[k]==replay[k] for k in ("ids","checksum")),"isolation")
    vm.finish()
    return dict(intro=intro,rows=rows,eos=eos,replay=replay)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("pkg",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--cores",type=int,choices=(1,2,4),required=True)
    args = cli.parse_args()
    require(not args.output.exists(),"new output required")
    cmd = command(args.pkg/"vm/disk.img",args.pkg/"data.bin",args.cores,accel="kvm",cpu="host")
    with Session(cmd) as vm:
        result = measure(vm,args.cores)
    with args.output.open("x") as f:
        json.dump(result,f)
