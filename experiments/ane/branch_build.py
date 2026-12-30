"""E199. Compile an isolated two-request schedule from the checked group."""
import os
from fanout import build,FLAGS,compile_host,folder,tempfile,Path,check,digest


def main():
    count=int(os.environ.get("ANE_BRANCH_PRODUCTS","2"))
    check(count in (1,2),"supported group")
    if count==1:build(1,key="branch-source")
    base=folder("branch-source" if count==1 else "fanout")
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="branch-")).resolve()
    for p in base.iterdir():
        if p.suffix in (".archive",".metallib",".inc",".mil") or p.name=="data.bin":
            (root/p.name).hardlink_to(p)
    check((root/"straight.inc").read_text().count("w.ahead->consume(")==count,"unexpected product count")
    print("source",digest((base/"window").read_bytes()),digest((root/"ahead.mil").read_bytes()))
    compile_host(root,FLAGS+["-DAIOS_PAIR_REQUEST"])
    Path("build/isa/branch").write_text(str(root)+"\n")


if __name__=="__main__":
    main()
