"""E356. Compare native observations, independent prefixes and free continuations."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_replay import check
from hybrid_validate import references

ROOT = Path(Path("build/capture/lens-image").read_text().strip())
SPEC = json.loads((ROOT/"lens.json").read_text())
FULL = len(SPEC["cuts"])-1
EXE = ROOT/"lens"
ALL,FORCED,FREE = range(3)


def link():
    check(sha256((ROOT/"lens.inc").read_bytes()).hexdigest()==SPEC["header"],"header")
    meta = json.loads((ROOT/"manifest.json").read_text())
    hashes = {f"op{i}":h for i,h in enumerate(meta["archives"])}
    hashes.update(meta["controls"])
    for key,h in hashes.items():
        check(sha256((ROOT/(key+".archive")).read_bytes()).hexdigest()==h,"archive")
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc","-framework",
                    "Metal","-framework","Foundation","-iquote",ROOT,Path(__file__).with_name("lens.mm"),
                    "-o",EXE],check=True,timeout=120)
    deps = subprocess.check_output(["otool","-L",EXE],text=True).lower()
    check(not any(s in deps for s in ("libtorch","libpython","mlx.","coreml","accelerate.framework",
          "onnxruntime")) and b"newLibraryWithSource:" not in EXE.read_bytes(),"runtime dependency")
    print("host",sha256(EXE.read_bytes()).hexdigest(),"weights",meta["weights_sha256"],"archives",len(hashes))


def run(requests):
    check(0<len(requests)<=64,"submission count")
    raw = bytearray()
    for mode,d,n,k,ids in requests:
        check(len(ids)==(n if mode==FREE else n+k-1),"wire length")
        raw.extend(struct.pack(f"<{4+len(ids)}I",mode,d,n,k,*ids))
    p = subprocess.run([EXE],input=raw,cwd="/",capture_output=True,timeout=240)
    print(p.stderr.decode().strip())
    check(not p.returncode,"native execution")
    results = []
    for line,(mode,d,n,k,ids) in zip(p.stdout.splitlines(),requests,strict=True):
        ms,gpu,*out = line.split()
        check(float(ms)>0 and float(gpu)>0 and len(out)==k*(FULL+1 if mode==ALL else 1),"response")
        results.append(([list(map(int,out[j:j+k])) for j in range(0,len(out),k)],float(gpu),float(ms)))
    return results


def main():
    check(sys.flags.no_site and sys.flags.isolated,"isolated Python required")
    link()
    a,b = references()
    rows = []
    for seq in (a,b):
        rows += [(ALL,FULL,6,13,seq[:18])]
        rows += [(FORCED,d,6,13,seq[:18]) for d in range(FULL+1)]
        rows += [(FREE,FULL,6,59,seq[:6])]
    rows += [(ALL,FULL,6,13,a[:18]),(ALL,FULL,64,1,a[:64])]
    result = iter(run(rows))
    saved = []
    for seq in (a,b):
        obs = next(result)[0]
        check(obs[-1]==seq[6:19],"target")
        for d in range(FULL+1):
            check(next(result)[0][0]==obs[d],"isolated prefix "+str(d))
        check(next(result)[0][0]==seq[6:],"autonomous reference")
        saved.append(obs)
    check(next(result)[0]==saved[0] and next(result)[0][-1]==a[64:],"reset and capacity")
    # A changed later input must leave every earlier readout unchanged.
    tests = [(ALL,FULL,6,13,a[:10]+b[10:18])]
    for d in (0,1,4,FULL//2,FULL-1,FULL):
        tests.extend([(FREE,d,6,9,a[:6]),(FREE,d,6,9,b[:6]),(FREE,d,6,9,a[:6])])
    result = iter(run(tests))
    check(all(x[:5]==y[:5] for x,y in zip(next(result)[0],saved[0],strict=True)),"lookahead")
    forced,free = [],[]
    for d in (0,1,4,FULL//2,FULL-1,FULL):
        x,y,z = [next(result)[0][0] for _ in range(3)]
        check(x==z,"reset")
        free.append(x)
        forced.append((FORCED,d,6,9,a[:6]+x[:-1]))
    for (out,_,_),expected in zip(run(forced),free,strict=True):
        check(out[0]==expected,"autonomous replay")
    for words,reason in [([ALL,0,1,1],"bounds"),([FREE,FULL,64,2],"bounds"),
                         ([FREE,FULL,1,1,0xffffffff],"token"),([FREE,FULL,2,2,9],"truncated tokens")]:
        p = subprocess.run([EXE],input=struct.pack(f"<{len(words)}I",*words),cwd="/",capture_output=True,timeout=60)
        check(p.returncode==1 and reason in p.stderr.decode(),"missing guard "+reason)
    print("PASS",2*(FULL+1)*13,"readout IDs across independent prefixes, two full 59-ID references,",
          "future input perturbation, autonomous replay, resets, four rejections")


if __name__=="__main__":
    main()
