"""E282+. Relink the proven long-context runtime with fresh dense projections."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

from dense_graph import lower
from indexed import lower as indexed
from optimize import fuse
from ir import check
from readers import readers
from straight import linked,compile_host,compile_one,save
from probes import folder,digest
from grouped import program

ISA=Path("experiments/isa")
BASE=folder("long-candidate")
EXTRA=["-DAIOS_JOIN_KV","-DAIOS_GROUPED","-DAIOS_LONG_SCHEDULE","-DAIOS_CHECK_CACHE","-DAIOS_CHAIN"]
RUNTIME="683803dcdec804e8ab93289a83cc260d85d4f6c29b651f23b22979fcaa481a04"


def runtime(base):
    # This revision of the backend has compiled non-projection functions.
    # It may only be reused with the audited graph, control ABI and weights.
    hashes=json.loads((ISA/"layout_hashes.json").read_text())["hashes"]
    for name,expected in hashes.items():
        if not name.endswith(".hpp"):
            check(digest((base/name).read_bytes())==expected,"runtime "+name)
    files=sorted(p for p in base.iterdir() if p.suffix in (".archive",".metallib")
                 or p.name in ("groups.json","strict.inc"))
    marker=digest("".join(p.name+":"+digest(p.read_bytes())+"\n" for p in files).encode())
    check(marker==RUNTIME,"runtime archive set")
    print("runtime files",len(files),marker,"control",hashes["window"])
    return files


def lower_all(root,raw):
    graph=indexed(fuse(raw),window=True)
    memory=json.loads((root/"prefill-memory.json").read_text())["slots"]
    actions,calls=linked(root,True)
    slots={}
    sources={}
    count=0
    for j,((op,args,out,body),(code,m,k),call) in enumerate(zip(graph.calls,actions,calls,strict=True)):
        if code!=5:continue
        fmt=tuple(memory[v.slot]["storage"] for v in args)
        check(op=="linear" and fmt==("float32","bf16") and args[1].shape==(m,k),"weight contract")
        check(call[2]==2 and [call[4],call[5],call[8]]==[memory[v.slot]["offset"] for v in (*args,out)],
              "operand address")
        code,threads,plan=lower(graph,op,args,out,fmt,body,None)
        check(plan["tile"]==32 and plan["rows"]==256 and not plan["bias"] and
              not plan["scalar_outputs"] and not plan["inner_tail"],"dynamic extent unsupported")
        # With no fringe the row count affects only grid size. Verify that
        # all smaller legal grids are exact prefixes of the full grid.
        for rows in (32,64,128,256):
            check(threads*rows//256==(rows//32)*(m//32)*32 and
                  rows*k*4<=memory[args[0].slot]["bytes"] and
                  rows*m*4<=memory[out.slot]["bytes"],"mini grid")
        src=("#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
             +readers(True)+"""
kernel void probe(device float* a [[buffer(0)]],device unsigned short* rawb [[buffer(1)]],
                  device float* o [[buffer(4)]],uint i [[thread_position_in_grid]]){
    BFRead b{rawb};
"""+code+"\n}\n")
        slot=slots.setdefault((m,k),len(slots))
        check(sources.setdefault(slot,src)==src,"unequal kernel alias")
        count+=1
    check(sources,"no dense work")
    print("captured dense calls",count,"pipelines",len(slots))
    return slots,sources


def build(source,root):
    from window_build import create
    files=runtime(BASE)
    raw=create(source,root,256)
    for name in ("window.inc","graph.inc","prefill.inc"):
        check((root/name).read_bytes()==(BASE/name).read_bytes(),"incompatible capture "+name)
    with (root/"data.bin").open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    meta=json.loads((root/"manifest.json").read_text())
    check(sha==meta["weights_sha256"],"weight image")
    print("PASS recaptured step, prefill, schedule and weights",sha)
    slots,sources=lower_all(root,raw)
    # No activation staging or duplicate weight panels in the direct image.
    for p in files:
        if p.stem not in ("squareFragments","wideFragments","tallFragments","fragmentProduct",
                          "weightFragments","activationFragments"):
            shutil.copyfile(p,root/p.name)
    (root/"schedule.inc").write_text("#include <array>\nconstexpr std::array<unsigned,std::size(tileOps)> projectionLayout{};\n")
    (root/"operands.inc").write_text("static constexpr bool directA=true,directW=true;\n"
                                      f"static constexpr unsigned fixedLayout[{len(slots)}]={{}};\n")
    (root/"straight.inc").write_text(program(root,direct_w=True,slots=slots))
    records=[]
    for (m,k),i in slots.items():
        blob=compile_one(sources[i])
        save(root,f"shape{i}",blob)
        records.append(dict(slot=i,m=m,k=k,archive=digest(blob)))
        print("matrix",i,m,k,digest(blob))
    compile_host(root,EXTRA+["-DAIOS_OPERANDS","-DAIOS_FIXED_SHAPES"])
    meta["linked_dense"]=dict(matrices=records,runtime=RUNTIME,rows=[32,64,128,256],
                              worker=digest((root/"window").read_bytes()))
    (root/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("dense worker",root)


def trial():
    from test_dense import verify_source
    from grouped import invoke,prompt
    source=Path("models/qwen3")
    verify_source(source)
    parent=Path(tempfile.mkdtemp(dir="build/isa",prefix="cached-")).resolve()
    root=parent/"dense"
    build(source,root)
    control=parent/"control"
    control.mkdir()
    for p in BASE.iterdir():
        if p.suffix in (".archive",".metallib",".inc") or p.name=="data.bin":
            (control/p.name).hardlink_to(p)
    compile_host(control,EXTRA)
    samples=[prompt(n) for n in (513,32,64,128,256,33,129,513)]
    gold=invoke(BASE,samples,2)
    for image in (control,root):
        got=invoke(image,samples,2)
        print(image.name,"logits",digest(got.tobytes()),"equal",got.tobytes()==gold.tobytes())
        check(got.tobytes()==gold.tobytes(),"initial gate")
    Path("build/isa/cached-window").write_text(str(parent)+"\n")
    print("PASS 16 full vocabulary rows, variable grids and request reset")


if __name__=="__main__":
    if len(sys.argv)==3:build(Path(sys.argv[1]),Path(sys.argv[2]))
    else:{"cached_link":trial}[sys.argv[1]]()
