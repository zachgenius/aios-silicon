"""Build an independent E409 Metal image with one file of original BF16 weights."""
from pathlib import Path
import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]/"isa"))
from one_scan import ONE,ROOT,inventory,digest,check
from one_metal import matrix,vector
from causal_pack import compile_one,save
from hybrid_replay import link

FAMILIES={"op":"manifest","seq":"sequence","tile":"tile","step":"step","depth":"depth",
          "branch_mm":"branch_mm","branch_reg":"branch_reg"}


def image(root,items,meta):
    # Merge at the original offsets. Preserve every gap and every non-panel byte.
    src=ROOT/"data.bin"
    check(digest(src)==meta["weights_sha256"],"base digest")
    dst=root/"data.bin"
    shutil.copyfile(src,dst)
    with dst.open("r+b") as out,(ROOT/"panel.bin").open("rb") as stream:
        for m,k,off,_ in items:
            data=stream.read(2*m*k)
            check(len(data)==2*m*k,"truncated panel")
            out.seek(off)
            out.write(data)
        check(not stream.read(1),"trailing panel")
    check(dst.stat().st_size==src.stat().st_size,"extent")
    sha=digest(dst)
    text=(ROOT/"graph.inc").read_text()
    check(text.count(meta["weights_sha256"])==1,"digest ABI")
    (root/"graph.inc").write_text(text.replace(meta["weights_sha256"],sha))
    meta["weights_sha256"]=sha
    print("weights",dst.stat().st_size,sha)


def main():
    pitch,items,plans=inventory()
    root=Path(tempfile.mkdtemp(dir=ROOT,prefix="one-"))
    print("build",root)
    info={p:json.loads((ROOT/(name+".json")).read_text()) for p,name in FAMILIES.items()}
    for name in ("resident.json","resident.inc","schedule.inc","tile.inc","sequence.inc","step.inc",
                 "depth.inc","branch_mm.inc"):
        shutil.copyfile(ROOT/name,root/name)
    image(root,items,info["op"])
    def copy(src,dst,sha):
        check(digest(ROOT/(src+".archive"))==sha,"archive "+src)
        for ext in (".archive",".metallib"):
            shutil.copyfile(ROOT/(src+ext),root/(dst+ext))
    cache={}
    def emit(name,src):
        if src not in cache:
            cache[src]=compile_one(src,indirect=True)
        save(root,name,cache[src])
        return digest(root/(name+".archive"))
    for family,data in info.items():
        for i,h in enumerate(data["archives"]):
            name=family+str(i)
            spec=plans.get((family,i))
            if spec:
                kind,m,k,width=spec
                code=(matrix if kind=="matrix" else vector)(m,k,width)
                data["archives"][i]=emit(name,code)
            elif family=="branch_mm" and i<3:
                src="panel"+str(i)
                sha=digest(ROOT/(src+".archive"))
                copy(src,name,sha)
                data["archives"][i]=sha
            else:
                copy(name,name,h)
    # Branch register index zero is shared with the tied vocabulary head.
    # Give internal products their own entries and keep that head unchanged.
    reg=info["branch_reg"]
    header=(ROOT/"branch_reg.inc").read_text()
    matches=list(re.finditer(r"\{(\d+),(\d+),(\d+),(\d+),(\d+)\}",header))
    check(len(matches)==len(items)+1,"register table")
    added={}
    patches=[]
    for match,(m,k,off,_) in zip(matches[:-1],items,strict=True):
        idx,_,threads,k8,n8=map(int,match.groups())
        check(threads==32*m and m%16==0,"grid")
        if k not in added:
            j=len(reg["archives"])
            added[k]=j
            reg["archives"].append(emit("branch_reg"+str(j),vector(m,k,4,pitch)))
        patches.append("{"+",".join(map(str,(idx,added[k],threads//4,k8,n8)))+"}")
    header=header[:matches[0].start()]+",\n".join(patches)+",\n"+header[matches[-1].start():]
    header=re.sub(r"alternatives=\d+",f'alternatives={len(reg["archives"])}',header)
    (root/"branch_reg.inc").write_text(header)
    reg["source"]=digest(root/"branch_reg.inc")
    for family,name in FAMILIES.items():
        (root/(name+".json")).write_text(json.dumps(info[family])+"\n")
    picks={f"branch_pick{i}":digest(ROOT/f"branch_pick{i}.archive") for i in range(2)}
    for name,h in {**info["op"]["controls"],**picks,"fork_rank":digest(ROOT/"fork_rank.archive")}.items():
        copy(name,name,h)
    for audit in (False,True):
        link(root,scheduled=True,tile=True,sequence=True,step=True,fork=True,rank=True,
             sibling="branch_width",audit=audit,dump=audit,branch_pick=picks)
    check(not any(p.is_symlink() for p in root.iterdir()),"external dependency")
    print("compiled",len(cache),"unique kernels")
    # Switch the lab worker only after both executables have linked.
    tmp=ROOT/(root.name+".link")
    tmp.symlink_to(root.name,target_is_directory=True)
    os.replace(tmp,ONE)
    print("PASS one-copy image",root.name)


if __name__=="__main__":
    main()
