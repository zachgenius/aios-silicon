"""One regular file, no network or physical devices. Synthetic model only."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from test_cli import package, call
from runtime_rebuild import PROMPT, LIMIT, reference, require, ROOT
from machine_image import inspect, embedded_tokenizer, STAMP, HEADER
from session_vm import command, Session, NONE


def boot_failure(cmd, reason):
    p = subprocess.run(cmd,stdin=subprocess.DEVNULL,capture_output=True,timeout=90)
    require(p.returncode==5 and b"AIOS ERROR "+reason in p.stdout and b"AIOS READY" not in p.stdout,
            (p.returncode,p.stdout[-240:],p.stderr[-160:]))


def flip(path, offset):
    with path.open("r+b") as f:
        f.seek(offset)
        byte = f.read(1)[0]
        f.seek(offset)
        f.write(bytes([byte^1]))


def exercise(tmp):
    src = tmp/"portable"
    package(src,parallel=True)
    out = tmp/"compiled.img"
    args = ["compile",src,"--machine","-o",out]
    call(*args,"--target","linux",reject="UEFI")
    call(*args,"--target","q35")
    call(*args,"--target","q35",reject="already exists")
    folder = tmp/"alone"
    folder.mkdir()
    image = folder/"service.img"
    shutil.move(out,image)
    info = json.loads(call("inspect",image))
    require(info==inspect(image) and embedded_tokenizer(image,info)==b"{}","embedded files")
    cmd = command(image,None,2)
    require(len(list(folder.iterdir()))==1 and sum("virtio-blk-pci" in v for v in cmd)==1,"drive count")
    gold = reference(PROMPT,LIMIT)[0]
    with Session(cmd) as vm:
        vm.start(2)
        first = vm.request(PROMPT,LIMIT)
        require(first["ids"]==gold,"synthetic reference")
        require(vm.request(PROMPT,3,gold[0])["ids"]==gold[:1],"EOS")
        vm.request(PROMPT,LIMIT,cancel=True)
        for msg in ("1 1 0 x",f"1 65 {NONE} 0",f"1 1 {NONE} 32",f"2 16 {NONE} 1 2"):
            log = vm.send(msg)
            require(b"AIOS REJECT" in log and b"AIOS IDS" not in log,"invalid request")
        while vm.count<32:
            row = vm.request(PROMPT,LIMIT)
            require(row["ids"]==gold and row["checksum"]==first["checksum"],"replay")
        vm.finish()
    reply = subprocess.check_output([sys.executable,"-BS",ROOT/"aios","session",image,
        "--tokens",str(LIMIT),"--raw-ids"],input=json.dumps(PROMPT)+"\n",text=True,
        stderr=subprocess.PIPE,timeout=120)
    require(json.loads(reply)==gold,"reboot")
    for offset in (0,STAMP+HEADER.size-1,1048576,info["disk"]["tokenizer_offset"],-1):
        pos = offset if offset>=0 else image.stat().st_size+offset
        flip(image,pos)
        call("inspect",image,reject="checksum")
        flip(image,pos)
    weight = info["disk"]["weight_offset"]
    flip(image,weight)
    call("inspect",image,reject="checksum")
    boot_failure(cmd,b"weight CRC")
    flip(image,weight)
    writable = [x.replace("readonly=on","snapshot=on") if "id=boot," in x else x for x in cmd]
    boot_failure(writable,b"writable disk")
    with image.open("r+b") as f:
        f.truncate(image.stat().st_size-512)
    call("inspect",image,reject="extent")
    boot_failure(cmd,b"disk size")
    print("PASS one disk, 32 requests, isolation, restart, host corruption, CRC, writable and truncated media")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp))
