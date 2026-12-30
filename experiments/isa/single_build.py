"""E180–181. Link the paired-query attention kernels into two isolated images."""
from pathlib import Path
import subprocess
import tempfile
from causal_pack import compile_one,save,GRAPH
from probes import folder,digest,check


def build(half):
    parent=folder("attention")
    name="single16" if half else "single32"
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix=name+"-")).resolve()
    omit={"pairedScores","pairedValues","valueShort","mergeShort","scores","dotRow",
          "normalizeRow","values","valueRow","combine"}
    if half:omit.update({"directSplit8x16","appendRows"})
    for p in parent.iterdir():
        if p.stem not in omit and (p.name in ("manifest.json","data.bin") or
                                   p.suffix in (".inc",".archive",".metallib")):
            (root/p.name).hardlink_to(p)
    src=Path(__file__).with_name("single.metal").read_text()
    def emit(key,text):
        raw=compile_one(text)
        save(root,key,raw)
        print(name,key,digest(raw))
    for width in (8,16,32):
        emit(f"single{width}",f"#define CACHE {'half4' if half else 'float4'}\n#define WIDTH {width}\n"+src)
    emit("reduceSingle","#define MERGE 1\n"+src)
    if half:
        pre=Path(__file__).with_name("attention.metal").read_text()
        for key in ("k","v"):
            pre=pre.replace("device const float* "+key+" ","device const half* "+key+" ")
        pre=pre.replace("Mat key;","simdgroup_half8x8 key;").replace("Mat value;","simdgroup_half8x8 value;")
        emit("directSplit8x16","#define R 1\n#define B 2\n#define SPLIT 1\n#define EXP2 1\n"+pre)
        append=(GRAPH/"window.metal").read_text().split("// 16x16 block")[0]
        check(append.count("appendRows")==1,"append")
        emit("appendRows",append.replace("appendRows","probe").replace("device float* o","device half* o")
             .replace("]=a[i];","]=half(a[i]);"))
    cmd=["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc","-Wl,-dead_strip",
         "-DAIOS_STRICT_WINDOW","-DAIOS_ONLINE","-DAIOS_SINGLE"]
    if half:cmd.append("-DAIOS_HALF_CACHE")
    subprocess.run([*cmd,"-framework","Metal","-framework","Foundation","-iquote",root,
                    GRAPH/"window.mm","-o",root/"window"],check=True,timeout=90)
    Path("build/isa",name).write_text(str(root)+"\n")
    raw=(root/"window").read_bytes()
    check(b"newLibraryWithSource:" not in raw,"source")
    print(name,"host",digest(raw))


if __name__=="__main__":
    build(False)
    build(True)
    print("PASS separate FP32 and FP16 KV deployments")
