"""Fixed-history feedback with a shared first output and independent CPU predictors."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import struct
import tempfile

from check_scale import PREFIX, guest, linux, metadata, require

CASES = [(prompt,n) for prompt in ([6471],PREFIX[:512]) for n in (1,64)]
STEPS = 63


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def summarize(rows,ghz):
    require(len(rows)==4*len(CASES) and 0<ghz<10,"feedback samples")
    ids=[r["ids"] for r in rows[:4]]
    checksums=[r["checksum"] for r in rows[:4]]
    for j,row in enumerate(rows):
        i=j%4
        require(row["ticks"]>0 and len(row["ids"])==CASES[i][1] and row["ids"]==ids[i]
                and row["checksum"]==checksums[i],"unstable feedback")
        if i%2:
            require(row["ids"][:1]==ids[i-1] and row["ticks"]>rows[j-1]["ticks"],"paired feedback")
    ticks=[[r["ticks"] for r in rows[i::4]] for i in range(4)]
    samples=[[(b-a)/ghz/1e6/STEPS for a,b in zip(ticks[i][1:],ticks[i+1][1:],strict=True)]
             for i in (0,2)]
    return dict(ids=ids,checksums=checksums,ticks=ticks,ms_per_step=samples)


def history(ids):
    require(len(ids)==4 and all(len(row)==n and all(type(x) is int and 0<=x<2**32 for x in row)
            for row,(_,n) in zip(ids,CASES,strict=True)) and ids[0]==ids[1][:1]
            and ids[2]==ids[3][:1],"reference history")
    return struct.pack("<128I",*ids[1],*ids[3])


def measure(pkg,tools,gguf,firmware,reference,control):
    info=metadata(pkg)
    index=json.loads((pkg/"aios.json").read_text())
    require(info["capacity"]==2048 and info["vocab"]>=30000 and index["kind"]=="session"
            and index["isa"]=="avx512f","feedback target")
    for key in ("guest.json","vm/disk.img","vm/engine.o"):
        require(digest(pkg/key)==index["files"][key],"changed "+key)
    require((control or gguf is not None) and (not control or reference is None),"feedback inputs")
    refs=None if reference is None else json.loads(reference.read_text())
    runs,clocks={},[]
    order=["native"] if control else ["native","guest","peer"]
    if refs is not None:
        order.reverse()
    for name in order:
        if name=="guest":
            runs[name],_,_=guest(pkg,index["profile"]["memory_mib"],firmware,CASES*4)
        else:
            with tempfile.TemporaryFile() as f:
                if name=="peer":
                    inputs=refs["runs"]["native"]["ids"] if refs else [r["ids"] for r in runs["native"][:4]]
                    f.write(history(inputs))
                    f.seek(0)
                rows,_,ghz=linux(tools/name,gguf if name=="peer" else pkg/"data.bin",
                                 mode="--feedback",cases=CASES,stdin=f)
                runs[name]=rows
                clocks.append(ghz)
        print("completed",name,flush=True)
    require(min(clocks)>0 and max(clocks)/min(clocks)<1.005,"unstable clock")
    results={k:summarize(rows,median(clocks)) for k,rows in runs.items()}
    base=results["native"]
    record=dict(order=order,ghz=clocks,runs=results,engine=index["files"]["vm/engine.o"],
                weights=info["files"]["data.bin"],native=digest(tools/"native"),
                history=hashlib.sha256(history(base["ids"])).hexdigest())
    if not control:
        require(all(results["guest"][k]==base[k] for k in ("ids","checksums")),"guest drift")
        record.update(peer=digest(tools/"peer"),gguf=digest(gguf))
        if refs:
            require(all(record[k]==refs[k] for k in ("engine","weights","native","peer","gguf","history"))
                    and all(results[name][k]==refs["runs"][name][k] for name in order
                            for k in ("ids","checksums")),"opposite order drift")
    print(json.dumps(record))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("package",type=Path)
    parser.add_argument("tools",type=Path)
    parser.add_argument("--gguf",type=Path)
    parser.add_argument("--firmware",type=Path)
    parser.add_argument("--reverse",type=Path,help="JSON record from forward order")
    parser.add_argument("--control",action="store_true",help="native only")
    a=parser.parse_args()
    measure(a.package,a.tools,a.gguf,a.firmware,a.reverse,a.control)
