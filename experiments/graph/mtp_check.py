"""E367. Link causal body and E366 readout. Check every selected row and reset."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from draft_test import BASE,MODES,PANEL,ROOT as HEAD,check,path

ROOT = Path((BASE/"mtp-image").read_text().strip())
EXE = ROOT/"predict"
PRIMARY = MODES.index((65536,True))
SMALL = MODES.index((16384,True))
FULL = MODES.index((0,False))


def fixtures():
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    raw = (PANEL/"panel.json").read_bytes()
    data = (ROOT/"trajectories.bin").read_bytes()
    signature = json.loads((ROOT/"inputs.json").read_text())
    meta = json.loads(raw)
    check(sha256(raw).hexdigest()==signature["panel"]==(HEAD/"panel.sha256").read_text() and
          [tuple(m) for m in meta["modes"]]==MODES and sha256(data).hexdigest()==signature["vectors"],"fixture")
    size = 4*meta["shape"][1]
    cursor = 0
    for c in meta["cases"]:
        c["row"] = size
        n = len(c["ids"])+31
        for name in ("x","y"):
            c[name] = data[cursor:cursor+n*size]
            cursor += n*size
    check(cursor==len(data)==2*size*signature["total"],"input bundle")
    print("paths",signature)
    return meta


def link(meta):
    # Only use a tied embedding after checking exact physical bytes.
    vocab,width = meta["shape"]
    slots = json.loads((ROOT/"memory.json").read_text())["slots"]
    weight, = [v for v in slots if v["storage"]=="bf16" and v["bytes"]==vocab*width*2]
    with (ROOT/"data.bin").open("rb") as f:
        f.seek(weight["offset"])
        check(sha256(f.read(weight["bytes"])).hexdigest()==meta["weights"],"untied vocabulary")
    (ROOT/"draft.inc").write_text((HEAD/"draft.inc").read_text())
    (ROOT/"tie.inc").write_text(f'constexpr size_t embeddingOffset={weight["offset"]};\n')
    for m in range(len(MODES)):
        for op in ("project","select"):
            for ext in ("archive","metallib"):
                p = HEAD/f"{op}{m}.{ext}"
                target = ROOT/p.name
                if not target.exists():
                    target.symlink_to(p)
                check(target.samefile(p),"stale head")
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                    "-framework","Metal","-framework","Foundation","-iquote",ROOT,
                    Path(__file__).with_name("mtp.mm"),"-o",EXE],check=True,timeout=120)
    deps = subprocess.check_output(["otool","-L",EXE],text=True).lower()
    check(not any(k in deps for k in ("libtorch","libpython","mlx.","coreml","accelerate.framework","onnxruntime"))
          and b"newLibraryWithSource:" not in EXE.read_bytes(),"runtime dependency")
    print("native predictor",sha256(EXE.read_bytes()).hexdigest(),"tied BF16 bytes",weight["bytes"])


def route(c,m):
    text,n = path(c,m)
    j = len(c["ids"])-1
    mask = 0
    for step in text:
        if step=="s":
            break
        mask |= 1<<j
        j += int(step)
    check(mask.bit_length()==n,"visited positions")
    return c,m,n,mask


def packet(c,m,n,mask):
    words = (c["ids"]+c["goal"])[:n+1]
    return struct.pack(f"<IIQ{n+1}I",n,m,mask,*words)+c["x"][:n*c["row"]]


def invoke(data,audit=False,error=None):
    p = subprocess.run([EXE,"audit" if audit else "run"],input=data,capture_output=True,cwd="/",timeout=180)
    if error:
        check(p.returncode==1 and error in p.stderr.decode(),"expected "+error)
        return
    print(p.stderr.decode().strip())
    check(p.returncode==0,"predictor")
    return p.stdout


def run(jobs,audit=False):
    check(0<len(jobs)<=64,"job limit")
    raw = invoke(b"".join(packet(*job) for job in jobs),audit)
    pos = 0
    times = []
    for c,m,n,mask in jobs:
        ms,*words = struct.unpack_from(f"<d{n}I",raw,pos)
        pos += 8+4*n
        check(ms>0,"GPU time")
        times.append(ms)
        for j,w in enumerate(words):
            slot = j-len(c["ids"])+1
            expected = c["picks"][m][slot] if mask>>j&1 else 0xffffffff
            check(w==expected,f'{c["name"]} mode {m} position {j} native {w} reference {expected}')
        if audit:
            length = n*c["row"]
            check(raw[pos:pos+length]==c["y"][:length],"native row drift "+c["name"])
            pos += length
    check(pos==len(raw),"response framing")
    return times


def main():
    meta = fixtures()
    link(meta)
    cases = meta["cases"]
    for m in (FULL,PRIMARY,SMALL):
        jobs = [(c,m,len(c["ids"])+31,((1<<32)-1)<<(len(c["ids"])-1)) for c in cases]
        jobs += [route(c,m) for c in reversed(cases)]
        run(jobs,audit=True)
        print("matched",m,"all anchors and reversed-order routes",sum(job[3].bit_count() for job in jobs),
              "native selections",sum(job[2] for job in jobs),"native hidden rows")
    sample = packet(*route(cases[0],PRIMARY))
    for raw,error in [(sample[:-1],"truncated target"),(struct.pack("<IIQ",64,0,0),"position or command"),
                      (struct.pack("<IIQ",4,0,16),"position or command"),
                      (struct.pack("<IIQ",1,len(MODES),0),"position or command"),
                      (sample[:16]+struct.pack("<I",meta["shape"][0])+sample[20:],"token range")]:
        invoke(raw,error=error)
    print("PASS 144 predictor requests and five malformed requests")


if __name__=="__main__":
    main()
