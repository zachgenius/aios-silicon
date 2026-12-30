"""E132–3. Change only register arithmetic in local copies of our controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from alu import Op,encode,envelope,disassemble
from image import entry
from probes import check,digest,replay,rows,slices,reference
from probes import folder


def lower(expr):
    # Fixed, two-level reduction tree. Leaves read adjacent input pairs.
    if expr in ("add","mul","sub"):
        return "xy",[Op(expr,0,0,1,tail=True)]
    if expr in ("fused_dot","maa"):
        return "xyzw",[Op("mul" if expr=="fused_dot" else "add",2,2,3,pair=True,tail=True),
                       Op("fma",0,0,1,2)]
    check(len(expr)==3 and set(expr)<=set("am"),"binary tree")
    a,b,c=[{"a":"add","m":"mul"}[k] for k in expr]
    return "xyzw",[Op(a,0,0,1,pair=True,tail=True),Op(b,1,2,3,pair=True),Op(c,0,0,1)]


def assemble(expr):
    name,ops=lower(expr)
    head,end=envelope(name)
    main=head+b"".join(map(encode,ops))+end
    check(disassemble(main)==(name,ops),"assembled fields")
    return main


def emit(dst,source,target):
    check((source,target) in {("add","mul"),("add","sub"),("aaa","mma"),
          ("mmm","aaa"),("maa","fused_dot")},"unapproved expression")
    root=folder("latest" if source=="add" else "variants")
    base=root/(source+".archive")
    lib=root/(source+".metallib")
    raw=base.read_bytes()
    start,n=slices(raw)[0x1000017,13]
    check(lib.read_bytes()==raw[start:start+n],"library differs")
    pos,old=entry(raw)
    new=assemble(target)
    check(assemble(source)==old and len(old)==len(new),"unsupported template")
    diffs=[(i,x^y) for i,(x,y) in enumerate(zip(old,new,strict=True)) if x!=y]
    expected={"mul":[(20,1)],"sub":[(23,8)],"mma":[(20,1),(26,1)],
              "aaa":[(20,1),(26,1),(30,1)],"fused_dot":[(20,1)]}
    check(diffs==expected[target],"unexpected edit")
    out=raw[:pos]+new+raw[pos+len(old):]
    check(entry(out)==(pos,new) and out[start:start+n]==lib.read_bytes(),"image check")
    path=dst/(target+".archive")
    path.write_bytes(out)
    print(source,"->",target,"changes",diffs,"sha256",digest(out))
    return lib,base,path


def controls(dst):
    x=rows(132)
    for target in ("mul","sub"):
        lib,base,path=emit(dst,"add",target)
        ref=folder("latest")/(target+".archive")
        check(entry(ref.read_bytes())[1]==assemble(target),"independent compiler comparison")
        a,_=replay(lib,base,x)
        b,msg=replay(lib,path,x)
        c,_=replay(lib,base,x)
        count=sum(u!=v for u,v in zip(a,b,strict=True))
        check(count>240 and a==c==tuple(reference("add",r) for r in x),"control")
        check(b==tuple(reference(target,r) for r in x),"generated result")
        print(msg,target,"distinguishing rows",count,"A/B/A exact")


if __name__=="__main__":
    with TemporaryDirectory(dir="build/isa") as tmp:
        controls(Path(tmp))
    print("PASS unchanged AIR and compiler wrapper, arithmetic selection verified")
