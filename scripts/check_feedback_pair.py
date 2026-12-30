"""Verify two feedback schedules against identical weights and full responses."""
import argparse
import json
from pathlib import Path

from check_attention import metadata, run, require
from check_attention_kvm import Session, command, sha
from check_scale import PREFIX

BOUNDARY=[(8,1),(255,4),(256,4),(257,4),(512,1),(512,64),(1985,64),(255,4)]
REQUESTS=[([6471],1),([6471],64),(PREFIX[:512],1),(PREFIX[:512],64)]


def measure(base,trial,firmware,linux):
    pair=[base,trial]
    infos=list(map(metadata,pair))
    engines=[]
    disks=[]
    memory=[]
    for j,(pkg,info) in enumerate(zip(pair,infos)):
        index=json.loads((pkg/"aios.json").read_text())
        require(info.get("feedback_heads",False)==bool(j) and info["attention"]=="shared"
                and info.get("parallel_rows") and info["capacity"]==2048 and info["prompt_tile"]==32
                and all(info[k]==infos[0][k] for k in ("source","files","stripes","projection","vocab"))
                and index["isa"]=="avx512f","incompatible programs")
        engine="native/engine.o" if linux else "vm/engine.o"
        engines.append(sha(pkg/engine))
        if not linux:
            require(index["kind"]=="session" and all(sha(pkg/f)==index["files"][f]
                    for f in ("vm/disk.img","guest.json",engine)),"guest identity")
            disks.append(index["files"]["vm/disk.img"])
            memory.append(index["profile"]["memory_mib"])
    require(engines[0]!=engines[1],"unchanged engine")
    result=dict(weights=infos[0]["files"]["data.bin"],programs=[m["program"] for m in infos],engines=engines)
    if linux:
        hashes=[]
        for p,m in zip(pair,infos):
            hashes.append(run(p,m,BOUNDARY,4,replay=1)[0])
        require(hashes[0]==hashes[1],"feedback response drift")
        result.update(cases=BOUNDARY,sha256=hashes[0])
    else:
        require(memory[0]==memory[1] and disks[0]!=disks[1],"guest geometry")
        gold=None
        ticks=[[],[]]
        order=[1,0,0,1]
        for i in order:
            with Session(command(pair[i]/"vm/disk.img",base/"data.bin",4,accel="kvm",cpu="host",
                                 memory_mib=memory[i],firmware=firmware)) as vm:
                require("avx512f" in vm.start(4),"guest ISA")
                vm.request(PREFIX[:8],1)
                rows=[vm.request(*case) for case in REQUESTS]
                sequence=[(r["ids"],r["checksum"]) for r in rows]
                if gold is None:
                    gold=sequence
                require(sequence==gold,"guest mismatch")
                first=gold[2][0][0]
                require(vm.request(PREFIX[:512],64,first)["ids"]==[first],"EOS")
                vm.request(PREFIX[:512],64,cancel=True)
                replay=vm.request(PREFIX[:512],1)
                require((replay["ids"],replay["checksum"])==gold[2],"cancellation replay")
                vm.finish()
            ticks[i].append([r["ticks"] for r in rows])
            print("checked",i,ticks[i][-1],flush=True)
        result.update(cases=[[len(ids),n] for ids,n in REQUESTS],disks=disks,ticks=ticks,order=order,
                      ids_checksums=gold,eos=True,cancel=True,replay=True)
    print(json.dumps(result))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("control",type=Path)
    cli.add_argument("candidate",type=Path)
    cli.add_argument("--linux",action="store_true")
    cli.add_argument("--firmware",type=Path)
    a=cli.parse_args()
    measure(a.control,a.candidate,a.firmware,a.linux)
