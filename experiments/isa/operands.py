"""E267–270. Fold FP32/BF16 panel transformations into dense SIMD matrix loads."""
import hashlib
import re
import sys

from lookup import (META, EXTRA, folder, link, digest, linked, require, compile_host,
                    compile_one, save, Path, tempfile, subprocess, np, prompt, record, snapshot)
from grouped import program, invoke
from tiles import worker, bench
from dense_codegen import shader

SHAPES = {"squareFragments":(2,2), "wideFragments":(1,2), "tallFragments":(2,1)}
MODES = ("A", "W", "AW")


def valid(m,k,call,weights,arena,rows):
    _,n,argc,_,x,b,_,_,y = call
    return (min(m,k,rows)>0 and (m|k|rows)%32==0 and argc==2 and n==rows*m
            and (x|b|y)%16==0 and 0<=b and b+m*k*2<=weights
            and weights<=x and x+rows*k*4<=arena
            and weights<=y and y+rows*m*4<=arena
            and (x+rows*k*4<=y or y+rows*m*4<=x)
            and max(m*k,rows*k,rows*m)<2**32)


def audit(base):
    # Pin the test fixture separately from the shape and address checks.
    for key,h in META["hashes"].items():
        if not key.endswith(".hpp"):
            require(digest((base/key).read_bytes())==h,"control "+key)
    code=(base/"prefill.inc").read_text()
    arena,weights=map(int,re.search(r"arena=(\d+),weights=(\d+)",code).groups())
    rows=int(re.search(r"contextLimit=(\d+)",code)[1])
    with (base/"data.bin").open("rb") as f:
        sha=hashlib.file_digest(f,"sha256").hexdigest()
    require((base/"data.bin").stat().st_size==weights and '"'+sha+'"' in code,"weight image")
    require(program(base)==(base/"straight.inc").read_text(),"control lowering")
    actions,calls=linked(base,True)
    edits=[]
    for (op,m,k),call in zip(actions,calls,strict=True):
        if op==5:
            require(valid(m,k,call,weights,arena,rows),"unsafe dense projection")
            edits.append((m,k))
    require(edits,"no projections")
    size=sum(m*k*2 for m,k in edits)
    scratch=max(rows*k*4 for _,k in edits)
    print("image",sha,"weights",weights,"ops",len(edits),"shapes",sorted(set(edits)),
          "weight panels",size,"activation workspace",scratch)
    # Non-model dimensions, range, alignment, aliasing, arity and grid errors.
    ok=[0,32*96,2,0,16384,0,0,0,24576]
    test=lambda c:valid(96,64,c,16384,36864,32)
    require(test(ok),"valid synthetic projection")
    for i,v in [(1,1),(2,3),(4,16383),(4,16388),(5,4112),(8,24560),(8,24592)]:
        bad=ok.copy()
        bad[i]=v
        require(not test(bad),"invalid projection accepted")
    print("PASS synthetic shape and 7 malformed plans")
    return size,scratch


def fixed_shapes(base,mode):
    text=(base/"schedule.inc").read_text()
    records=re.findall(r"if\(a.x==(\d+) && a.y==(\d+)\)layout\[j\]=(\d+);",text)
    schedule={(int(m),int(k)):int(l) for m,k,l in records}
    shapes=sorted({(m,k) for op,m,k in linked(base,True)[0] if op==5})
    require(len(records)==len(schedule) and set(shapes)==set(schedule),"shape coverage")
    slots={shape:i for i,shape in enumerate(shapes)}
    layouts=[schedule[s] for s in shapes]
    header="static constexpr unsigned fixedLayout[]={"+",".join(map(str,layouts))+"};\n"
    kernels={}
    for (m,k),i in slots.items():
        layout=layouts[i]
        require(layout<len(SHAPES),"layout")
        r,c=list(SHAPES.values())[layout]
        kernels["shape"+str(i)]=shader(mode,r,c,shape=(m,k))
        print("fixed",i,"matrix",m,k,"tile",16*r,16*c)
    return slots,header,kernels


def build(base,mode):
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="operands-"+mode+"-")).resolve()
    exclude=set(SHAPES)|{"fragmentProduct"}
    if "A" in mode:exclude.add("activationFragments")
    if "W" in mode:exclude.add("weightFragments")
    link(root,base,exclude=exclude)
    (root/"groups.json").hardlink_to(base/"groups.json")
    flags=["-DAIOS_OPERANDS"]
    if mode.startswith("fixed"):
        slots,header,kernels=fixed_shapes(base,mode)
        flags.append("-DAIOS_FIXED_SHAPES")
    else:
        slots,header=None,""
        kernels={name:shader(mode,r,c) for name,(r,c) in SHAPES.items()}
    for name,src in kernels.items():
        require(not (root/(name+".archive")).exists() and not (root/(name+".metallib")).exists(),"archive collision")
        raw=compile_one(src)
        save(root,name,raw)
        print(mode,name,digest(raw))
    (root/"operands.inc").write_text(
        header+f"static constexpr bool directA={int('A' in mode)},directW={int('W' in mode)};\n")
    (root/"straight.inc").write_text(program(root,direct_w="W" in mode,slots=slots))
    compile_host(root,EXTRA+flags)
    return root


def verify(images,size,scratch):
    rng=np.random.default_rng(267)
    cases=[rng.integers(0,151936,n).tolist() for n in
           (513,1,15,16,17,31,32,33,63,64,65,127,128,129,255,256,257,288,511,512)]
    cases+=[cases[0],[0,151935]*128]
    tests=[(cases,4),([prompt(4096)],64)]
    gold=[]
    base_size=None
    for key,root in images.items():
        print(key,"worker",digest((root/"window").read_bytes()))
        require((root/"data.bin").samefile(images["selected"]/"data.bin"),"different weights")
        for j,(ids,k) in enumerate(tests):
            result=invoke(root,ids,k)
            if j==0:require(result[0].tobytes()==result[-2].tobytes(),"request isolation")
            if key=="selected":gold.append(result)
            failures=[len(x) for x,a,b in zip(ids,gold[j],result,strict=True) if a.tobytes()!=b.tobytes()]
            print(key,"lengths",list(map(len,ids)),"k",k,"hash",digest(result.tobytes()),"fail",failures)
            require(not failures,"score mismatch")
        cmd,env=worker(root)
        p=subprocess.run(cmd,env=env,input=record(prompt(4096),32),capture_output=True,timeout=60,check=True)
        info=p.stderr.decode()
        alloc,cache=map(int,re.search(r"GPU Apple M3 Max positions=4127 allocated=(\d+) cache=(\d+)",info).groups())
        require("policy=native" in info and "single width=16 bytes=4" in info,"precision")
        if key=="selected":base_size=alloc
        delta=(size if "W" in key else 0)+(scratch if "A" in key else 0)
        require(base_size-alloc==delta,"memory delta")
        print(key,"positions 4127 tracked Metal bytes",alloc,"cache",cache,"saved",delta)
        for n,k in ((0,1),(32769,1),(1,65)):
            p=subprocess.run(cmd,env=env,input=np.array([n,k],"<u4").tobytes(),capture_output=True,timeout=10)
            require(p.returncode==1 and b"request bounds" in p.stderr and not p.stdout,"limits")
    print("PASS 152 full vocabulary rows per image, request isolation, limits and allocation accounting")


def timing(images):
    names={key:worker(root) for key,root in images.items()}
    data=bench(names,[prompt(4096),prompt(256)],32,iterations=6,pause=.15)
    for n in (4096,256):
        ref=np.asarray(data[n,"selected"])
        for key in list(names)[1:]:
            x=np.asarray(data[n,key])
            print(n,key,"paired first decode wall gpu",*np.median(ref/x,axis=0).round(4),
                  "wins",*(ref>x).sum(axis=0),"of",len(x))


if __name__=="__main__":
    stage,=sys.argv[1:]
    snapshot()
    base=folder("long-candidate")
    size,scratch=audit(base)
    images={"selected":base}
    if stage.startswith("shape_"):
        MODES=("fixed","fixedW")
        images["W"]=folder("operands-W")
    if stage in ("operand_build","shape_build"):
        for mode in MODES:images[mode]=build(base,mode)
        verify(images,size,scratch)
        for mode in MODES:Path("build/isa/operands-"+mode).write_text(str(images[mode])+"\n")
    elif stage in ("operand_time","shape_time"):
        for mode in MODES:images[mode]=folder("operands-"+mode)
        timing(images)
    else:raise ValueError(stage)
