"""Compare exact AVX-512F softmax loops on the two E708 score layouts."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile

from check_attention import metadata, panel, require, run
from check_scale_cost import peak_mode, stage

BM = Path(__file__).resolve().parents[1]/"experiments/baremetal"
MODES = ["e708","one","two","four","transpose","one-scalef","transpose-scalef"]


def assembly(path):
    # Count direct RSP-relative vector operands, including setup and cold paths.
    # This excludes indirect stack addressing and does not count runtime spills.
    code = subprocess.check_output(["objdump","-Cd","-Mintel",path],text=True)
    found = {}
    for block in code.split("\n\n"):
        label = block.split("\n",1)[0]
        if not re.search(r"<void (row_norm|normalized_values)<",label):
            continue
        name = label.split("<void ")[1].split(">(")[0]+">"
        found[name] = {w:len(re.findall(r"\b"+w+r"WORD PTR \[rsp",block)) for w in ("ZMM","YMM","XMM")}
    require(found,"no row symbols")
    return found


def isolated():
    cpu=Path("/proc/cpuinfo").read_text().split()
    require({"avx512f","avx2","f16c","fma"}<=set(cpu),"requires AVX-512F profile")
    guest = (BM.parent/"freestanding/guest.cpp").read_text()
    start = guest.index("inline float exp(float v)")
    exp = guest[start:guest.index("\n}",start)+2].replace("INFINITY","__builtin_inff()")
    source = (BM/"row_trial.cpp").read_text().replace("// GUEST_EXP",exp)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"trial"
        subprocess.run(["g++","-std=c++20","-O3","-mavx2","-mfma","-mf16c",
                        "-ffp-contract=off","-fno-strict-aliasing","-DAIOS_AVX2","-DAIOS_ZMM",
                        "-DAIOS_PEAK=1","-I",BM,"-x","c++","-","-o",exe],
                       input=source,text=True,check=True)
        samples={d:[[] for m in MODES] for d in (64,128)}
        for line in subprocess.check_output([exe],text=True).splitlines():
            d,r,m,ns=map(int,line.split())
            require(ns>0 and len(samples[d][m])==r,"iteration")
            samples[d][m].append(ns)
        for d,rows in samples.items():
            require(all(len(v)==2*len(MODES) for v in rows),"coverage")
            print("median ms",d,[round(median(v)/1e6,3) for v in rows])
        print(json.dumps(dict(modes=MODES,ns=samples,stack=assembly(exe))))


def stage_rows(pkg,dest,scalef):
    bm,insert = stage(dest,pkg)
    shutil.copy2(pkg/"program.inc",dest/"program.inc")
    (dest/"data.bin").symlink_to((pkg/"data.bin").resolve())
    if not scalef:
        insert("shared_attention.hpp","row_norm<C,Stride,width,true,true>","row_norm<C,Stride,width,true>")
    return bm


def guest(pkg,test,firmware,prefill=False,zen5=False):
    from check_attention import canonical_digest
    from check_attention_kvm import run_pair, sha
    from hardware import load, select
    disks,engines=[],[]
    old=None
    modes=("avx512-rows","avx512-prefill") if prefill else ("avx512","avx512-rows")
    if zen5:
        modes=("avx512-prefill",)*2
    layouts=[]
    for path,mode in zip((pkg,test),modes):
        info=metadata(path)
        manifest=json.loads((path/"aios.json").read_text())
        profile=load(path/"vm/target.toml")
        require(manifest["kind"]=="session" and profile==manifest["profile"]
                and select(profile)==manifest["isa"]=="avx512f" and peak_mode(path)==mode
                and info["attention"]=="shared" and info["projection"]==("zen5" if zen5 and path==test else "register")
                and info["capacity"]==2048 and info["vocab"]>=30000 and info["prompt_tile"]==32
                and all(sha(path/f)==manifest["files"][f] for f in ("vm/engine.o","vm/disk.img","guest.json")),
                "requires matching shared AVX-512 control and trial sessions")
        # E713 portable programs predate the conditional prefill blocks.
        # A fresh pair can use identical portable programs in both modes.
        files=info["files"].copy()
        layouts.append(files["data.bin"])
        if zen5:
            require(path==pkg or profile.get("microarchitecture")=="zen5","wrong CPU tuning profile")
            files["data.bin"]=canonical_digest(path,info)
        key=(files,info["source"],profile["memory_mib"])
        if not (prefill or zen5):
            key+=(info["program"],)
        require(old is None or old==key,"different programs, weights or memory")
        old=key
        disks.append(manifest["files"]["vm/disk.img"])
        engines.append(manifest["files"]["vm/engine.o"])
    require(engines[0]!=engines[1] and disks[0]!=disks[1],"unchanged engine")
    detail=dict(engines=engines,peak=["avx512"]*2,projections=["register"]*2,
                normalization=["e708","transpose-scalef"])
    if prefill:
        detail.update(normalization=["transpose-scalef"]*2,prefill=["standard","avx512"])
    if zen5:
        detail.update(normalization=["transpose-scalef"]*2,prefill=["avx512"]*2,
                      projections=["register","zen5"],layouts=layouts)
    run_pair(pkg,test,firmware,profile["memory_mib"],info["capacity"],disks,
             files["data.bin"],["shared"]*2,detail,reverse=True)


def compare(pkg,rounds,scalef):
    info=metadata(pkg)
    require(peak_mode(pkg)=="avx512" and info["attention"]=="shared" and
            info["projection"]=="register" and info["capacity"]==2048 and info["vocab"]>=30000,
            "requires the E708 vector peak profile")
    cases=panel(2048)
    with tempfile.TemporaryDirectory() as root:
        test=Path(root)
        bm=stage_rows(pkg,test,scalef)
        subprocess.run([bm/"native.sh",test,test/"native","avx512f","avx512-rows"],check=True)
        hashes=[hashlib.sha256((d/"native/engine.o").read_bytes()).hexdigest() for d in (pkg,test)]
        require(hashes[0]!=hashes[1],"unchanged engine")
        stack=assembly(test/"native/engine.o")
        require(any("row_norm" in key for key in stack),"missing kernel")
        expected=None
        samples=[[],[]]
        for r in range(rounds):
            for i in ((0,1) if r%2==0 else (1,0)):
                result,us=run((pkg,test)[i],info,cases,4)
                if expected is None:
                    expected=result
                require(result==expected,"response drift")
                samples[i].append(us)
                print("checked",i,us,flush=True)
        print(json.dumps(dict(scalef=scalef,cases=cases,capacity=2048,threads=4,program=info["program"],
                              weights=info["files"]["data.bin"],engines=hashes,sha256=expected,
                              samples_us=samples,stack=stack)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("package",type=Path,nargs="?")
    cli.add_argument("--rounds",type=int,choices=(1,2,4),default=2)
    cli.add_argument("--scalef",action="store_true")
    cli.add_argument("--guest",type=Path,help="pair the control with this compiled guest")
    cli.add_argument("--zen5",action="store_true",help="compare E719 and tuned projection sessions")
    cli.add_argument("--prefill",action="store_true",help="compare E713 rows with the AVX-512 prefill profile")
    cli.add_argument("--firmware",type=Path)
    args=cli.parse_args()
    require(not args.zen5 or (args.guest and not args.prefill),"--zen5 requires a guest pair without --prefill")
    require(not args.prefill or args.guest,"--prefill requires --guest")
    if args.guest:
        require(args.package and not args.scalef,"--guest requires a control session")
        guest(args.package,args.guest,args.firmware,args.prefill,args.zen5)
    else:
        require(not args.firmware,"--firmware requires --guest")
        if args.package:
            compare(args.package,args.rounds,args.scalef)
        else:
            require(not args.scalef,"isolated runs already cover both exponent variants")
            isolated()
