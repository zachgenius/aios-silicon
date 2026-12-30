"""Lower an audited one-row capture to a freestanding AArch64 text image."""
import hashlib
from pathlib import Path
import re
import struct
import subprocess
import sys

HERE=Path(__file__).resolve().parent
SOURCE=Path("models/qwen3")
GRAPH="6fbe5fc72b64cc493b2e8651ce5b2e5c14856de397358da98272a795c55ba272"


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def straight_line(src):
    """Specialize by operation and extent. Bind every operand address at compile time."""
    prefix,tail=src.split("constexpr Call calls[]=")
    table,rest=tail.split("struct BFRead")
    reader,code=rest.split("inline void apply(")
    bodies=dict(re.findall(r"case (\d+):\{(.*?)break;\}",code,re.S))
    ops=re.findall(r"\{(\d+),(\d+),(\d+),\d+,\{([\d,]+)\}\}",table)
    check(len(ops)==table.count("{{")+table.count("},{")+1 and len(bodies)==22,"incomplete schedule")
    funcs={}
    steps=[]
    for key,count,arity,offsets in ops:
        args=[*range(int(arity)),4]
        off=offsets.split(",")
        name=f"op_{key}_{count}"
        body=bodies[key]
        check(len(off)==5 and body.count("}(idx);")==1,"body")
        argspec=",".join("unsigned char* p"+str(i) for i in args)
        values=",".join("m+"+off[i] for i in args)
        for i in args:
            body=body.replace(f"m+h.off[{i}]",f"p{i}")
        check("h.off" not in body and "h." not in body,"unexpected operand")
        body=body.replace("[&](uint i){",f"for(uint idx=0;idx<{count};++idx)[&](uint i){{")
        function=f"static __attribute__((noinline)) void {name}({argspec},uint* err){{{body}}}"
        check(funcs.setdefault(name,function)==function,"shape mismatch")
        steps.append(f"    {name}({values},err);"+(" if(*err)return;" if "bad(err)" in body else ""))
    print("direct calls",len(ops),"specializations",len(funcs))
    return "\n".join([prefix+"struct BFRead"+reader,*funcs.values(),
                      "static void evaluate(unsigned char* m,uint* err){",*steps,"}"])


def lower(src):
    # The compiler already emits each scalar implementation. Restrict this
    # adapter to the exact reviewed projection expression and constant widths.
    pattern=(r"BFRead b\{rawb\};uint batch=i/(\d+);uint l=\(batch\)\*(\d+)\+\(i/\1%1\)\*\2;"
             r"uint r=\(0\)\*(\d+);float s=0;for\(uint j=0;j<\2;\+\+j\)"
             r"s\+=a\[l\+j\]\*b\[r\+\(i%\1\)\*\2\+j\];o\[i\]=s;")
    def emit(m):
        rows,width,total=map(int,m.groups())
        check(total==rows*width and width%16==0,"projection size")
        print("NEON",rows,width)
        return f"o[i]=dot<{width}>(a+(i/{rows})*{width},rawb+(i%{rows})*{width});"
    src,n=re.subn(pattern,emit,src)
    check(n==6,"unrecognized projection")
    src=src[:src.index("const char *metalSource")]+src[src.index("struct BFRead"):]
    return re.sub(
        r"std::bit_cast<(\w+)>\(",r"__builtin_bit_cast(\1,",straight_line(src))


def extract(binary):
    # Use the system linker as a static layout tool. Only the self-contained
    # __TEXT bytes enter the VM. No dyld or Mach-O loader runs in the guest.
    b=binary.read_bytes()
    magic,cpu,_,kind,count,_,flags,_=struct.unpack_from("<8I",b)
    check((magic,cpu,kind)==(0xfeedfacf,0x100000c,2) and flags&1,"ARM64 static")
    p=32
    size=entry=base=None
    for _ in range(count):
        cmd,n=struct.unpack_from("<II",b,p)
        if cmd==0x19:
            name,va,span,off,length,maximum,prot=struct.unpack_from("<16sQQQQII",b,p+8)
            name=name.rstrip(b"\0")
            check(name in (b"__PAGEZERO",b"__TEXT",b"__LINKEDIT"),name)
            if name==b"__TEXT":
                check(not off and span==length and prot==5 and not length%16384,"RX")
                size,base=length,va
        elif cmd==5:  # LC_UNIXTHREAD, ARM_THREAD_STATE64
            check(struct.unpack_from("<II",b,p+8)==(6,68),"ARM thread")
            entry=struct.unpack_from("<Q",b,p+16+32*8)[0]-base
        else:
            check(cmd in (2,0x2a),"unexpected load command")
        p+=n
    check(size and entry and p<=entry<size,"entry")
    check(not subprocess.check_output(["nm","-u",binary]).strip(),"undefined symbol")
    asm=subprocess.check_output(["otool","-tvV",binary],text=True)
    check(not re.search(r"\s(?:br|blr|svc)\s",asm),"unexpected indirect dispatch or system call")
    check("fmla" in asm and "hvc" in asm,"missing NEON or guest exit")
    print("checked ARM64 disassembly, direct calls only, no svc")
    return b[:size],entry


def build(root,out):
    for line in (HERE.parent/"qwen/SHA256SUMS").read_text().splitlines():
        sha,name=line.split()
        check(digest(SOURCE/name)==sha,name)
    path=root/"graph.inc"
    check(digest(path)==GRAPH,"graph digest")
    src=path.read_text()
    sha=re.search(r'digest\[\]="(\w+)"',src)[1]
    check(digest(root/"data.bin")==sha,"weights")
    print("capture",GRAPH,"weights",sha)
    out.mkdir(parents=True,exist_ok=False)
    (out/"program.inc").write_text(lower(src))
    weight=int(re.search(r",weights=(\d+);",src)[1])
    base,stride=map(int,re.search(r"stateBase=(\d+),stateStride=(\d+)",src).groups())
    off,length=map(int,re.search(r"outputs\[\]=\{ \{(\d+),(\d+)\}",src).groups())
    link(out,root/"data.bin",weight,base,stride,off,length)


def arena_layout(data,weight,base,stride,off,length,*,wide=False):
    check(weight==data.stat().st_size,"arena")
    return arena_geometry(weight,base,stride,off,length,wide=wide)


def arena_geometry(weight,base,stride,off,length,*,wide=False):
    pad=-weight%16384
    check(weight<=off and off+length<=base,"arena")
    size=(base+stride+pad+16383)//16384*16384
    # Retain the original 3 GiB ARM mapping bound. Portable x86 offsets
    # are size_t and remain bounded by the typed IR arena limit.
    limit=(6 << 30) if wide else 0xc0000000
    check(0<=weight<=base and stride>=0 and size<=limit and length>0 and length%4==0,"guest address space")
    return dict(weightBytes=weight,pad=pad,immutable=weight+pad,
                scoreOffset=off,scoreBytes=length,dataBytes=size)


def link(out,data,weight,base,stride,off,length,*,profile=None):
    """Link the guest and its local launcher with a checked static memory map."""
    import os
    sys.path.insert(0,str(HERE.parent/"baremetal"))
    from hardware import load,select
    target=load(profile or os.getenv("AIOS_ARM_PROFILE",HERE.parent/"baremetal/targets/arm64.toml"))
    check(select(target,base+stride+32768)=="neon","ARM64 guest target required")
    program=(out/"program.inc").read_text()
    flags=["-D"+name for name in ("AIOS_LONG_REQUEST","AIOS_XL_REQUEST") if "#ifndef "+name in program]
    exe=out/"linked"
    subprocess.run(["xcrun","clang++",*flags,"-arch",target["architecture"],"-std=c++20","-O3","-ffreestanding",
                    "-nostdinc","-nostdlib","-fno-exceptions","-fno-rtti","-fno-stack-protector",
                    "-fno-builtin","-fno-strict-aliasing","-ffp-contract=off","-fPIC",
                    "-static","-Wl,-e,_entry,-dead_strip,-no_uuid","-iquote",out,
                    HERE/"guest.cpp","-o",exe],check=True)
    code,entry=extract(exe)
    (out/"guest.bin").write_bytes(code)
    layout=arena_layout(data,weight,base,stride,off,length)
    check(0<len(code)<0x10000000,"text size")
    layout.update(textBytes=len(code),entryOffset=entry)
    (out/"layout.h").write_text("".join(f"constexpr size_t {k}={v};\n" for k,v in layout.items()))
    print("guest",digest(out/"guest.bin"),layout)
    host=out/"launch"
    subprocess.run(["xcrun","clang++",*flags,"-std=c++20","-O2","-Wall","-Werror","-iquote",out,
                    HERE/"launch.cpp","-framework","Hypervisor","-o",host],check=True)
    subprocess.run(["codesign","--force","-s","-","--entitlements",HERE/"guest.plist",host],check=True)
    print("PASS freestanding text, no undefined symbols, launcher",digest(host))


if __name__=="__main__":
    build(*(Path(x).resolve() for x in sys.argv[1:]))
