"""E346–347. Make a separate, offline, trajectory-only diagnostic image."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from hybrid_profile import PLAN
from hybrid_replay import check

BASE = Path("build/capture")
ROWS = 16


def layout(root):
    meta = json.loads((root/"manifest.json").read_text())
    slots = json.loads((root/"memory.json").read_text())["slots"]
    end = meta["memory"]["constant_bytes"]
    const = {v["offset"]:v for v in slots if v["offset"] < end}
    calls = re.findall(r"\{(\d+),(\d+),(\d+),(\d+),\{([\d,]+)\}\}",(root/"graph.inc").read_text())
    groups = list(map(int,(root/"schedule.inc").read_text().splitlines()[1].split("{")[1].split("}")[0].split(",")))
    check(len(groups)==len(calls)==meta["dispatches"],"incomplete schedule")
    values = sums = inputs = 0
    spans,fields = [],[]
    for group,(k,n,c,t,raw) in zip(groups,calls,strict=True):
        check((group in (1,2))==(int(k) in meta["simd_kernels"]),"projection group")
        if group not in (1,2):
            fields.append("{}")
            continue
        _,w,_,_,y = map(int,raw.split(","))
        count = int(n)
        slot = const[w]
        size = slot["bytes"]
        check(int(c)==2 and int(t)==32*count and slot["storage"]=="bf16" and
              0<size<=end-w and size%4096==0 and size%(2*count)==0 and w%16==0 and
              end<=y<=meta["memory"]["arena_bytes"]-4*count and count%4==y%16==0,"matrix layout")
        spans.append((w,w+size))
        fields.append(f"{{{values},{sums},{size},{inputs}}}")
        inputs += 2*size//count
        values += count*4
        sums += size//4096*4
    spans.sort()
    check(all(a[1]<=b[0] for a,b in zip(spans,spans[1:])) and groups.count(1)==1 and groups[-1]==1,
          "overlapping operands or head")
    print("feedback projections",len(spans),"logical bytes",sums*1024,"head",const[int(calls[-1][-1].split(",")[1])]["bytes"],
          "nonprojections",len(calls)-len(spans),"local",groups.count(3))
    print("per position output B",values,"checksum B",sums,"max positions",ROWS)
    resident = json.loads((root/"resident.json").read_text())
    boundary = inputs + resident["stride"]
    print("projection inputs B",inputs,"state writes",sum(v["state"] for v in resident["outputs"]),
          "boundary row B",boundary)
    return (f"constexpr unsigned boundaryBytes={boundary},valueBytes={values},sumBytes={sums},rows={ROWS};\n"
            "constexpr Field fields[]={"+",".join(fields)+"};\n"),values,sums,boundary


def main():
    sys.path.append(str(Path(__file__).resolve().parents[1]/"isa"))
    from causal_pack import compile_one,save
    spec,values,sums,boundary = layout(PLAN)
    root = Path(tempfile.mkdtemp(dir=BASE,prefix="feedback-")).resolve()
    for f in PLAN.iterdir():
        if f.suffix in (".inc",".archive",".metallib",".bin",".json"):
            (root/f.name).symlink_to(f.resolve())
    (root/"feedback.inc").write_text(spec)
    meta = json.loads((root/"manifest.json").read_text())
    for name,h in {**{f"op{i}":h for i,h in enumerate(meta["archives"])},**meta["controls"]}.items():
        check(sha256((root/(name+".archive")).read_bytes()).hexdigest()==h,"changed archive")
    print("layout",sha256(spec.encode()).hexdigest(),"weights",meta["weights_sha256"])
    shader = Path(__file__).with_suffix(".metal").read_text()
    for key,step in [("recordY",values),("restoreY",values),("scanW",sums),
                     ("recordX",boundary),("restoreX",boundary)]:
        src = f"#define STEP {step//4}u\n#define {key} 1\n"+shader
        raw = compile_one(src,indirect=True)
        save(root,key,raw)
        print(key,sha256(raw).hexdigest())
    exe = root/"audit"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-DAIOS_HYBRID_SCHEDULE","-DAIOS_HYBRID_AUDIT",
                    "-DAIOS_FEEDBACK_COST","-ffp-contract=off","-fobjc-arc","-framework","Metal","-framework",
                    "Foundation","-iquote",root,Path(__file__).with_name("hybrid.mm"),"-o",exe],check=True,timeout=120)
    deps = subprocess.check_output(["otool","-L",exe],text=True).lower()
    check(not any(s in deps for s in ("libtorch","libpython","mlx.","coreml","accelerate.framework","onnxruntime"))
          and b"newLibraryWithSource:" not in exe.read_bytes(),"runtime dependency")
    (BASE/"feedback-cost").write_text(str(root)+"\n")
    print("PASS diagnostic host",sha256(exe.read_bytes()).hexdigest(),"root",root)


if __name__=="__main__":
    main()
