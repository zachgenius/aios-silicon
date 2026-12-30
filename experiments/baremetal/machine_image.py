"""AIOS image v1. A single regular, read-only GPT disk for the q35 VM."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

from compare import require
from disk_crc import provider_sectors
from hardware import select, validate

MIB = 1 << 20
STAMP = 64 << 10             # Reserved before the first partition
HEADER = struct.Struct("<8sI32s")
MAGIC = b"AIOSIMG1"
WEIGHTS = 65*MIB
LIMIT = 64*MIB


def extents(size, tokenizer):
    require(type(size) is int and type(tokenizer) is int and 0<tokenizer<=LIMIT,"tokenizer extent")
    blocks = provider_sectors(size)
    start = WEIGHTS+((size+MIB-1)//MIB)*MIB
    total = start+((tokenizer+MIB-1)//MIB+1)*MIB
    return dict(weight_offset=WEIGHTS,weight_bytes=size,weight_sectors=blocks,
                tokenizer_offset=start,tokenizer_bytes=tokenizer,disk_bytes=total)


def initialize(pkg):
    # Invoked inside image.sh's new staging directory, before compiling boot.c.
    layout = extents((pkg/"data.bin").stat().st_size,(pkg/"tokenizer.json").stat().st_size)
    size = layout["disk_bytes"]
    token = layout["tokenizer_offset"]
    with open("disk.img","xb") as out:
        out.truncate(size)
    partitions = ("label: gpt\nstart=2048,size=131072,type=U\n"
                  f"start={WEIGHTS//512},size={(token-WEIGHTS)//512},type=470f2479-1350-4331-bb31-37b5102df38f\n"
                  f"start={token//512},size={(size-token-MIB)//512},type=560e7961-b2bb-44c9-9b6b-25e7ae278a9f\n")
    subprocess.run(["sfdisk","--quiet","disk.img"],input=partitions,text=True,check=True)
    with open("storage.h","a") as h:
        print("#define AIOS_WEIGHT_LBA",WEIGHTS//512,file=h)
        print("#define AIOS_DISK_SECTORS",size//512,file=h)


def checksum(f):
    # Includes GPT, ESP, manifest, both raw partitions and padding. Omit only
    # the digest field itself. This detects accidental changes, not forgery.
    f.seek(0)
    h = hashlib.sha256(f.read(STAMP+HEADER.size-32))
    f.seek(STAMP+HEADER.size)
    while chunk := f.read(4*MIB):
        h.update(chunk)
    return h.digest()


def validate_manifest(info, size):
    from build import arena_geometry
    require(info["version"]==1 and info["kind"]=="machine","machine image version")
    disk = info["disk"]
    require(disk==extents(disk["weight_bytes"],disk["tokenizer_bytes"]) and size==disk["disk_bytes"],
            "machine image extent")
    meta = info["model"]
    args = meta["link_args"]
    require(meta["version"]==2 and meta["parallel_rows"] is True and len(args)==5
            and all(type(x) is int and x>=0 for x in args) and args[0]==disk["weight_bytes"]
            and 2<=meta["capacity"]<=8192 and 0<meta["vocab"] and args[-1]==4*meta["vocab"],
            "machine model layout")
    require(info["arena"]==arena_geometry(*args,wide=True),"machine arena")
    if "guest_text" in info:
        desc=info["guest_text"]
        require(desc["kind"]=="byte-bpe-v1" and desc["input_limit"]==64 and
                desc["source"]==meta["files"]["tokenizer.json"] and 0<desc["bytes"]<=16<<20 and
                len(desc["sha256"])==64 and 0<meta["vocab"]<65536,"guest tokenizer")
    if "search" in info:
        from search_plan import validate_plan
        validate_plan(info["search"],meta)
    profile = validate(info["profile"])
    require(profile["platform"]=="uefi" and profile["memory_mib"] in (3072,6144,8192)
            and info["isa"]==select(profile,info["arena"]["dataBytes"]),"machine target")


def inspect(path):
    require(path.is_file(),"expected regular machine image")
    with path.open("rb") as f:
        f.seek(STAMP)
        raw = f.read(HEADER.size)
        require(len(raw)==HEADER.size,"truncated machine image")
        magic,n,expected = HEADER.unpack(raw)
        require(magic==MAGIC and 0<n<=MIB-STAMP-HEADER.size,"machine image header")
        require(WEIGHTS < os.fstat(f.fileno()).st_size <= WEIGHTS+(6<<30)+LIMIT+MIB,
                "machine image extent")
        info = json.loads(f.read(n))
        require(isinstance(info,dict),"machine manifest")
        validate_manifest(info,os.fstat(f.fileno()).st_size)
        require(checksum(f)==expected,"machine image checksum")
    return info


def embedded_tokenizer(path, info):
    disk = info["disk"]
    with path.open("rb") as src:
        src.seek(disk["tokenizer_offset"])
        data = src.read(disk["tokenizer_bytes"])
    require(hashlib.sha256(data).hexdigest()==info["model"]["files"]["tokenizer.json"],"tokenizer digest")
    return data


def publish(pkg, dest, isa, profile):
    from build import arena_geometry, digest
    vm = pkg/"vm"
    path = vm/"disk.img"
    meta = json.loads((pkg/"guest.json").read_bytes())
    layout = extents((pkg/"data.bin").stat().st_size,(pkg/"tokenizer.json").stat().st_size)
    info = dict(version=1,kind="machine",isa=isa,profile=profile,model=meta,disk=layout,
                arena=arena_geometry(*meta["link_args"],wide=True),
                engine=digest(vm/"engine.o"),efi=digest(vm/"BOOTX64.EFI"))
    if (pkg/"guest-text.json").is_file():
        info["guest_text"]=json.loads((pkg/"guest-text.json").read_bytes())
        require(info["guest_text"]["sha256"]==digest(pkg/"codec.bin"),"guest codec changed")
    if (pkg/"search.json").is_file():
        info["search"] = json.loads((pkg/"search.json").read_bytes())
    validate_manifest(info,path.stat().st_size)
    raw = json.dumps(info,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
    require(STAMP+HEADER.size+len(raw)<=MIB,"oversized manifest")
    with path.open("r+b") as f:
        for key,prefix in (("data.bin","weight"),("tokenizer.json","tokenizer")):
            h = hashlib.sha256()
            start = layout[prefix+"_offset"]
            f.seek(start)
            with (pkg/key).open("rb") as src:
                while chunk := src.read(4*MIB):
                    f.write(chunk)
                    h.update(chunk)
            require(f.tell()==start+layout[prefix+"_bytes"] and h.hexdigest()==meta["files"][key],
                    "image input changed")
        f.seek(STAMP)
        f.write(HEADER.pack(MAGIC,len(raw),bytes(32))+raw)
        stamp = checksum(f)
        f.seek(STAMP+HEADER.size-32)
        f.write(stamp)
        f.flush()
        os.fsync(f.fileno())
    require(inspect(path)==info,"image readback")
    os.link(path,dest)  # Same filesystem, refuses an existing destination.


if __name__=="__main__":
    initialize(Path(sys.argv[1]))
