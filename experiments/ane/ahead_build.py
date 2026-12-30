"""E193. Specialize one dependency-free projection of the pinned joined image."""
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,"experiments/isa")
from straight import compile_host,folder,digest,check,body


def main():
    base=folder("joined")
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="ahead-")).resolve()
    for p in base.iterdir():
        if p.name!="straight.inc" and (p.suffix in (".archive",".metallib",".inc") or p.name=="data.bin"):
            (root/p.name).hardlink_to(p)
    code="".join(body(root,t,True,False) for t in (False,True))
    check(digest(code.encode())=="611025bc85edbdcaf56e8e78f8f2632ebb97fe20e3e602b6dcc5edab9d5945d3"
          and digest((root/"prefill.inc").read_bytes())=="c42c577f5fbb9b544e66819a0dde7fc6f2ebb604ff853fea5e756fffec805e15",
          "unverified prefix graph")
    # The existing activation remains live for K/V. Only bypass Q and
    # redirect the next normalization's input, leaving no read of stale Q.
    q="""    product<projectionLayout[10]>(2048,1024,1196331008,0,1192136704);
    ordinary<3>(w.pre[10],131072,1192136704,315362304,315362560,1194233856);"""
    check(code.count(q)==1,"projection edge")
    branch="""    if(auto future=w.ahead->consume(z.start)){
        auto c=pp::calls[11];
        bind(0,future);bind(1,w.data,c.off[1]);bind(2,w.data,c.off[2]);bind(4,w.data,c.off[4]);
        dispatch(w.pre[c.kernel],c.threads);
    }else{
"""+q+"\n    }"
    (root/"straight.inc").write_text(code.replace(q,branch))
    mil=Path(__file__).with_name("query.mil").read_text()
    check(mil.count(", 1, 64]")==2,"input and output axes")
    (root/"ahead.mil").write_text(mil.replace(", 1, 64]",", 1, 256]"))
    compile_host(root,["-DAIOS_JOIN_KV","-DAIOS_AHEAD","-framework","QuartzCore","-framework","IOSurface"])
    Path("build/isa/ahead").write_text(str(root)+"\n")
    print("E193 isolated image",digest((root/"ahead.mil").read_bytes()))


if __name__=="__main__":
    main()
