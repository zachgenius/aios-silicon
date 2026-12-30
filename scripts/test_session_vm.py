"""Offline q35 interactive tests. Only synthetic weights enter the guest."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from test_cli import package, call
from runtime_rebuild import ROOT, PROMPT, LIMIT, reference, require
from session_vm import command, Session, NONE


def negative(disk, data, expected, writable=False, cpu="qemu64"):
    cmd = command(disk,data,1,cpu=cpu)
    if writable:
        cmd = [s.replace("readonly=on","snapshot=on") if "id=weights," in s else s for s in cmd]
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True,timeout=90)
    require(p.returncode==5 and b"AIOS ERROR "+expected+b"\r\n" in p.stdout and
            b"AIOS READY" not in p.stdout and b"AIOS INFER" not in p.stdout,
            repr((p.stdout[-200:],p.stderr[-200:])))
    print("PASS refused",expected.decode())


def extended(tmp,mode,capacity=2048):
    from test_decoder_graph import checkpoint, envelope, sources
    src = tmp/"shards"
    src.mkdir()
    graph = tmp/"full.json"
    description=checkpoint(src,capacity)
    if capacity>2048:
        (src/"config.json").write_text(json.dumps(dict(max_position_embeddings=capacity)))
        description.update(source=sources(src))
    graph.write_bytes(envelope(description))
    pkg = tmp/"long"
    call("compile",src,"--graph",graph,"--parallel","--prefill-tile",32,"--attention",mode,
         "--target","q35","--bootable","--interactive","-o",pkg,site=True)
    ids = [(i*7+i//3)%32 for i in range(capacity)]
    with Session(command(pkg/"vm/disk.img",pkg/"data.bin",2)) as vm:
        vm.start(2)
        short = vm.request(PROMPT,LIMIT)
        for length,n in ((513,2),(capacity-63,64),(capacity,1)):
            gold = reference(ids[:length],n)[0]
            require(vm.request(ids[:length],n)["ids"]==gold,"extended result")
        for line in (f"{capacity} 2 {NONE} "+" ".join(map(str,ids)), f"1 65 {NONE} 1"):
            require(b"AIOS REJECT 1" in vm.send(line),"extended bounds")
        vm.request(ids[:513],64,cancel=True)
        eos = reference(ids[:513],1)[0][0]
        require(vm.request(ids[:513],8,eos)["ids"]==[eos],"extended EOS")
        after = vm.request(PROMPT,LIMIT)
        require((short["ids"],short["checksum"])==(after["ids"],after["checksum"]),"long replay")
        vm.finish()
    print("PASS extended prefill, output cap, cancellation, EOS and replay",capacity)


def exercise(tmp):
    src = tmp/"source.aios"
    package(src, parallel=True)
    pkg = tmp/"session.aios"
    args = ["compile",src,"--target","q35","--bootable","--interactive","-o",pkg]
    call(*args,"--ids","2",reject="only boot images")
    call(*args)
    call("inspect",pkg)
    disk, weights = pkg/"vm/disk.img",pkg/"data.bin"
    gold = reference(PROMPT,LIMIT)[0]
    with Session(command(disk,weights,2)) as vm:
        vm.start(2)
        a = vm.request(PROMPT,LIMIT)
        require(a["ids"]==gold,"reference")
        require(vm.request(PROMPT,LIMIT,gold[0])["ids"]==gold[:1],"EOS")
        for line in ("1 1 0 x",f"1 65 {NONE} 1",f"1 1 {NONE} 32",f"2 16 {NONE} 1 2"):
            require(b"AIOS REJECT" in vm.send(line),"bad request accepted")
        vm.request(PROMPT,LIMIT,cancel=True)
        b = vm.request(PROMPT,LIMIT)
        require((a["ids"],a["checksum"])==(b["ids"],b["checksum"]),"isolation")
        vm.finish()
    print("PASS cancellation, two-core boot, EOS, bounds and isolation")
    raw = json.dumps(PROMPT)+"\n"
    out = subprocess.check_output([sys.executable,"-S",ROOT/"aios","session",pkg,"--raw-ids",
                                   "--tokens",str(LIMIT)],input=(raw*2).encode(),timeout=120)
    require([json.loads(line) for line in out.splitlines()]==[gold,gold],"CLI session")
    bad=tmp/"test.img"
    content=bytearray(weights.read_bytes())
    content[len(content)//2]^=1
    bad.write_bytes(content)
    negative(disk,bad,b"weight CRC")
    bad.write_bytes(content[:-512])
    negative(disk,bad,b"disk size")
    negative(disk,weights,b"writable disk",writable=True)
    wide=tmp/"zmm.aios"
    call("compile",src,"--target","q35-zmm","--bootable","--interactive","-o",wide)
    negative(wide/"vm/disk.img",wide/"data.bin",b"unsupported avx512f",cpu="max,-avx512f")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp))
        for mode in ("blocked","fused"):
            work = Path(tmp)/mode
            work.mkdir()
            extended(work,mode)
        # Enter the 8192-slot ABI with a 2049+64 workload affordable under TCG.
        work=Path(tmp)/"xl"
        work.mkdir()
        extended(work,"blocked",2112)
