"""E332. Follow one Qwen4 stream to the final complete packet with an FP64 oracle."""
import array
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from route_smoke import H, M, GOLD, check, check_row


def main():
    check(sys.flags.no_site and sys.flags.isolated and sys.byteorder=="little","use python3 -I -S")
    root = Path(Path("build/capture/resident-qwen").read_text().strip()).resolve()
    spec = json.loads((root/"resident.json").read_text())
    exe = root/"resident"
    sizes = [16*H,4*M,8,4*H,64]
    check(spec["steps"]==3 and [v["bytes"] for v in spec["outputs"]]==sizes*3,"image layout")
    depth = 63
    rng = random.Random(3320)
    xs = [array.array("f",(rng.gauss(0,.09) for _ in range(H))).tobytes() for _ in range(depth)]
    wire = b"".join(struct.pack("<II",0,int(t==0))+b"".join(xs[t:t+3]) for t in range(0,depth,3))
    print("host",hashlib.sha256(exe.read_bytes()).hexdigest(),"input",hashlib.sha256(wire).hexdigest())
    with tempfile.TemporaryDirectory() as d:
        ref = Path(d)/"reference"
        subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off",
                        Path(__file__).with_name("route_reference.cpp"),"-o",ref],check=True,timeout=60)
        gold = subprocess.run([ref],input=b"".join(xs),stdout=subprocess.PIPE,check=True,timeout=180).stdout
    check(len(gold)==depth*GOLD,"reference coverage")

    def collect(mode,extra):
        p = subprocess.run([exe,mode],cwd="/",input=wire,capture_output=True,timeout=150)
        report = p.stderr.decode()
        print(report.strip())
        check(p.returncode==0 and f"commands=21 waits=21 state_readback={extra*depth}" in report,mode)
        check(len(p.stdout)==depth*(extra+sum(sizes[3:])),"response size")
        return p.stdout

    public = collect("run",0)
    observed = collect("observe",sum(sizes[:3]))
    errors, routes = [],set()
    prior = bytes(12*H)
    for t in range(depth):
        start = t*sum(sizes)
        conv = observed[start:start+16*H]
        memory = observed[start+16*H:start+16*H+4*M]
        offset = start+sum(sizes[:3])
        check(struct.unpack_from("<q",observed,offset-8)[0]==t+1,"counter")
        visible = observed[offset:start+sum(sizes)]
        check(public[t*len(visible):(t+1)*len(visible)]==visible,"visible bytes")
        # The upstream cache retains four rows. FP64 needs only the trailing three.
        check(b"".join(conv[i:i+12] for i in range(0,len(conv),16))==prior,"history shift")
        prior = b"".join(conv[i+4:i+16] for i in range(0,len(conv),16))
        try:
            ids,err = check_row(visible[:-64]+prior+memory+visible[-64:],gold[t*GOLD:(t+1)*GOLD])
        except ValueError as exc:
            raise ValueError(f"position {t+1}: {exc}") from exc
        routes.add(ids)
        errors.append(err)
    print("unique ordered routes",len(routes),"last relative L2",*errors[-1])
    for name,vals in zip(("residual","history","memory"),zip(*errors)):
        print(name,"max relative L2",max(vals),"position",vals.index(max(vals))+1)
    print("PASS 63 consecutive positions, ordered FP64 routes, state, history shifts, counters and public bytes")


if __name__=="__main__":
    main()
