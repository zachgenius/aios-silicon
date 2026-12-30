"""E366. Compile candidate addressing into a native BF16 readout."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from draft_rules import MODES
from hybrid_profile import PLAN
from hybrid_replay import check


def main():
    sys.path.append(str(Path(__file__).resolve().parents[1]/"isa"))
    from causal_pack import compile_one,save
    base = Path("build/capture")
    panel = Path((base/"draft-panel").read_text().strip())
    data = (panel/"panel.json").read_bytes()
    meta = json.loads(data)
    vocab,width = meta["shape"]
    spec = json.loads((PLAN/"manifest.json").read_text())
    calls = re.findall(r"\{(\d+),(\d+),(\d+),(\d+),\{([\d,]+)\}\}",(PLAN/"graph.inc").read_text())
    op,n,c,t,raw = calls[-1]
    offset = int(raw.split(",")[1])
    slots = json.loads((PLAN/"memory.json").read_text())["slots"]
    check(len(calls)==spec["dispatches"] and int(op) in spec["simd_kernels"] and
          int(n)==vocab and int(c)==2 and int(t)==32*vocab and width%128==0 and
          0<=offset<=spec["memory"]["constant_bytes"]-vocab*width*2 and
          any(s["offset"]==offset and s["storage"]=="bf16" and s["bytes"]==vocab*width*2 for s in slots),
          "terminal projection")
    with (PLAN/"data.bin").open("rb") as f:
        f.seek(offset)
        check(sha256(f.read(vocab*width*2)).hexdigest()==meta["weights"],"checkpoint head mismatch")
    print("matched compiled head",offset,vocab,width,meta["weights"])
    root = Path(tempfile.mkdtemp(dir=base,prefix="draft-head-")).resolve()
    (root/"data.bin").symlink_to((PLAN/"data.bin").resolve())
    shader = Path(__file__).with_suffix(".metal").read_text()
    sizes = []
    for m,(k,history) in enumerate(MODES):
        count = k or vocab
        check(0<count<=vocab<=(1<<20) and width*vocab<1<<31,"capacity")
        sizes.append(count+64*history)
        source = f"#define WIDTH {width}u\n#define BASE {count}u\n#define HISTORY {int(history)}u\n"+shader
        for kind in ("project","select"):
            raw = compile_one(("#define PROJECT\n" if kind=="project" else "")+source)
            save(root,kind+str(m),raw)
            print(m,k,history,kind,sha256(raw).hexdigest())
    inc = f"constexpr unsigned width={width},vocab={vocab},weightOffset={offset};\n"
    (root/"draft.inc").write_text(inc+"constexpr unsigned rows[]={"+",".join(map(str,sizes))+"};\n")
    exe = root/"head"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                    "-framework","Metal","-framework","Foundation","-iquote",root,
                    Path(__file__).with_suffix(".mm"),"-o",exe],check=True,timeout=120)
    deps = subprocess.check_output(["otool","-L",exe],text=True).lower()
    check(not any(k in deps for k in ("libtorch","libpython","mlx.","coreml","accelerate.framework","onnxruntime"))
          and b"newLibraryWithSource:" not in exe.read_bytes(),"runtime dependency")
    (root/"panel.sha256").write_text(sha256(data).hexdigest())
    (base/"draft-head").write_text(str(root)+"\n")
    print("PASS native host",sha256(exe.read_bytes()).hexdigest(),root)


if __name__=="__main__":
    main()
