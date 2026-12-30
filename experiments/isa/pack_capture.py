"""E158. Verify graph identities and provision a separate image for packing tests."""
import tempfile
import shutil
from pathlib import Path
from backend import verify_source
from causal_block import SOURCE,ROOT,check,digest
from window_build import create
from pack_plan import packing
from ir import Graph
from memory import layout


def fixture():
    g=Graph()
    x=g.input("x",(32,64),"float32")
    w=g.input("w",(32,64),"float32")
    codes=[]
    def project(a):
        codes.append((5,32,64))
        return g.emit("linear",[a,w],(32,32),"")
    first=project(x)
    codes.append((0,0,0))
    y=g.emit("cast",[first],x.shape,"")
    project(x)
    project(y)
    project(x)
    project(x.view((1,32,64)))
    project(x.view((1,32,64)))
    # A fresh value may have the exact same storage as x.
    codes.append((0,0,0))
    z=g.emit("new",[w],x.shape,"")
    g.outputs["out"]=project(z.view((1,32,64)))
    rows=layout(g,{},True)["slots"]
    check(rows[x.slot]["offset"]==rows[z.slot]["offset"],"fixture did not recycle storage")
    check(packing(g,codes,32)==[0,-1,0,3,4,5,5,-1,8],"identity and overwrite")
    for bad in [(5,64,64),(5,32,128)]:
        try:
            packing(g,[bad]+codes[1:],32)
        except ValueError:
            continue
        raise ValueError("wrong projection shape accepted")
    print("PASS repeated inputs, non-packing calls, scratch overwrite, views, recycled offsets and shapes")


def main():
    fixture()
    for name in ("config.json","model.safetensors","tokenizer.json"):
        verify_source(SOURCE/name)
    dest=Path(tempfile.mkdtemp(dir="build/isa",prefix="shared-")).resolve()
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        work=Path(tmp)/"image"
        create(SOURCE,work,256)
        for name in ("graph.inc","prefill.inc","window.inc","manifest.json","prefill-memory.json"):
            b=(work/name).read_bytes()
            check(b==(ROOT/name).read_bytes(),"recapture drift "+name)
            print(name,digest(b))
        shutil.copy2(work/"packing.inc",dest/"packing.inc")
    for p in ROOT.iterdir():
        if p.name=="data.bin":
            (dest/p.name).hardlink_to(p)
        elif p.suffix in (".inc",".archive",".metallib") or p.name=="manifest.json":
            shutil.copy2(p,dest/p.name)
    print("PASS identical captured schedules and weights manifest, plan",digest((dest/"packing.inc").read_bytes()))
    Path("build/isa/shared").write_text(str(dest)+"\n")


if __name__=="__main__":
    main()
