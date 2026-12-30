"""Compile the local SIMD variants into a separate, strict deployment."""
from pathlib import Path
import shutil
import tempfile
from attention_lanes import measure
from causal_pack import compile_one,save
from probes import folder,check,digest

TILES=((8,32),(16,32),(8,64),(16,64))


def build():
    pairs,masks=measure()
    expected=[(lane//16*4+lane//2%4)*8+lane//8%2*4+lane%2*2 for lane in range(32)]
    check(masks==[1,8] and pairs==[(x,x+1) for x in expected],"unsupported SIMD layout")
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="attention-")).resolve()
    for p in folder("decoder").iterdir():
        if p.name=="data.bin":
            (root/p.name).hardlink_to(p)
        elif p.name=="manifest.json" or p.suffix in (".archive",".metallib",".inc"):
            shutil.copy2(p,root/p.name)
    src=Path(__file__).with_name("attention.metal").read_text()
    for rows,keys in TILES:
        name=f"online{rows}x{keys}"
        raw=compile_one(f"#define R {rows//8}\n#define B {keys//8}\n"+src)
        save(root,name,raw)
        print(name,"bytes",len(raw),"archive",digest(raw))
    for rows,keys in ((8,16),(8,32),(8,64),(16,32)):
        name=f"scaled{rows}x{keys}"
        raw=compile_one(f"#define R {rows//8}\n#define B {keys//8}\n#define EXP2 1\n"+src)
        save(root,name,raw)
        print(name,"bytes",len(raw),"archive",digest(raw))
    for kind in ("compactSplit","directSplit"):
        for rows,keys in ((8,16),(8,32),(16,32)):
            name=f"{kind}{rows}x{keys}"
            options="#define COMPACT 1\n" if kind=="compactSplit" else ""
            options+=f"#define R {rows//8}\n#define B {keys//8}\n#define SPLIT 1\n#define EXP2 1\n"
            raw=compile_one(options+src)
            save(root,name,raw)
            print(name,"bytes",len(raw),"archive",digest(raw))
    build_split(root)
    save(root,"packKV",compile_one(Path(__file__).with_name("attention_pack.metal").read_text()))
    for rows,keys in TILES:
        name=f"compact{rows}x{keys}"
        raw=compile_one(f"#define R {rows//8}\n#define B {keys//8}\n#define COMPACT 1\n"+src)
        save(root,name,raw)
        print(name,"bytes",len(raw),"archive",digest(raw))
    Path("build/isa/attention").write_text(str(root)+"\n")
    print("PASS separate deployment and strict tile archives")


def build_split(root):
    src=Path(__file__).with_name("attention.metal").read_text()
    for keys in (32,64):
        name=f"split8x{keys}"
        raw=compile_one(f"#define R 1\n#define B {keys//8}\n#define SPLIT 1\n"+src)
        save(root,name,raw)
        print(name,"bytes",len(raw),"archive",digest(raw))
    save(root,"onlineMerge",compile_one(Path(__file__).with_name("attention_merge.metal").read_text()))


if __name__=="__main__":
    build()
