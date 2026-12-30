"""E746. Read scheduler accounting for the four vCPU threads of our own VM."""
import argparse
import json
from pathlib import Path
import re
import time

from check_long_pair import package
from check_text_panel import prompt
from session_vm import Session, command, require


def snapshot(pid):
    rows={}
    for thread in Path(f"/proc/{pid}/task").iterdir():
        match=re.fullmatch(r"CPU ([0-3])/KVM",(thread/"comm").read_text().strip())
        if match:
            rows[int(match[1])]=list(map(int,(thread/"schedstat").read_text().split()))
    require(sorted(rows)==list(range(4)),"expected four KVM vCPUs")
    return [rows[i] for i in range(4)]


def measure(base,tile,fixture):
    import numpy as np
    boots=[]
    for key,pkg in zip("abba",(base,tile,tile,base)):
        info,memory,files=package(pkg)
        require(info.get("kv_tile",0)==(64 if key=="b" else 0),"traversal order")
        with np.load(fixture,allow_pickle=False) as data:
            require(json.loads(data["source"].item())==info["source"],"source")
            cases,_=prompt(data["ids"].tolist(),info["capacity"],info["vocab"])
        cmd=command(pkg/"vm/disk.img",pkg/"data.bin",4,accel="kvm",cpu="host",memory_mib=memory)
        with Session(cmd+["-name","guest=aios,debug-threads=on"]) as vm:
            vm.start(4)
            warm=vm.request(*cases[0])
            rows=[]
            for _ in range(3):
                before=snapshot(vm.proc.pid)
                start=time.monotonic_ns()
                r=vm.request(*cases[1])
                elapsed=time.monotonic_ns()-start
                after=snapshot(vm.proc.pid)
                counters=[[x-y for x,y in zip(a,b,strict=True)] for a,b in zip(after,before,strict=True)]
                require(all(len(c)==3 and min(c)>=0 and c[0]>0 for c in counters),"scheduler counter")
                require(len(r["ids"])==64 and 0<r["first"]<r["ticks"],"split")
                rows.append(dict(**r,elapsed_ns=elapsed,schedstat=counters))
            replay=vm.request(*cases[0])
            require(all(warm[k]==replay[k] for k in ("ids","checksum")),"replay")
            vm.finish()
        boots.append(dict(mode=key,engine=files["vm/engine.o"],rows=rows))
        require(all(r[k]==boots[0]["rows"][0][k] for r in rows for k in ("ids","checksum")),"drift")
        print("completed",key,flush=True)
    print(json.dumps(dict(boots=boots)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("base","tile","fixture"):
        cli.add_argument(name,type=Path)
    measure(**vars(cli.parse_args()))
