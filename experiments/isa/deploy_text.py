"""Create a relocatable native text deployment. The original model stays outside Git."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import sys
from straight import body,compile_host,folder,digest,check,save
from matrix_wide import wide,tile,generate,STOCK,WIDE
from backend import verify_source

SOURCE=Path("models/qwen3")


def main(name):
    check(name in ("straight","joined","reused"),"unknown linked path")
    base=folder(name)
    verify_source(SOURCE/"tokenizer.json")
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="deploy-")).resolve()
    flags=["-DAIOS_TEXT"]
    if name=="joined":flags.append("-DAIOS_JOIN_KV")
    if name=="reused":flags.append("-DAIOS_REUSE")
    # Only the compiler needs headers. Emit the two measured matrix regions
    # against the normal AIR, requiring byte identity with both references.
    with tempfile.TemporaryDirectory(dir="build/isa") as d:
        stage=Path(d)
        for p in base.glob("*.inc"):(stage/p.name).hardlink_to(p)
        code="".join(body(base,t,name=="joined",name=="reused") for t in (False,True))
        check(code==(stage/"straight.inc").read_text(),"stale sequence")
        compile_host(stage,flags)
        shutil.copy2(stage/"window",root/"window")
        (root/"reasoning").hardlink_to(root/"window")
    for key,offset,emitter,expected in (("squareFragments",700,tile,STOCK),("wideFragments",612,wide,WIDE)):
        raw=(base/(key+".archive")).read_bytes()
        new=generate(key,raw,offset,emitter,expected)
        check(new==raw,"unverified change")
        save(root,key,new)
    keep={"directSplit8x16","onlineMerge","single16","reduceSingle","pickRow","localNorm","projected",
          "tallFragments","activationFragments","fragmentProduct","weightFragments","appendRows",
          "project","choose","feedback"}
    if name=="joined":keep.add("joined")
    for p in base.iterdir():
        if p.name=="counts.txt" or (p.suffix in (".archive",".metallib") and
                (p.stem in keep or p.stem.startswith(("pre","step","nativepre","nativestep")))):
            shutil.copy2(p,root/p.name)
    shutil.copy2(SOURCE/"tokenizer.json",root/"tokenizer.json")
    # APFS clone when available. Never rewrite the source weight file.
    copy=subprocess.run(["cp","-c",base/"data.bin",root/"data.bin"],capture_output=True)
    if copy.returncode:shutil.copyfile(base/"data.bin",root/"data.bin")
    exe=root/"reasoning"
    print("selected",name,"files",len(list(root.iterdir())),"host",digest(exe.read_bytes()))
    subprocess.run(["otool","-L",exe],check=True)
    env={k:v for k,v in os.environ.items() if not k.startswith("AIOS_")}
    p=subprocess.run([exe,"The capital of Italy is"],cwd="/",env=env,capture_output=True,timeout=90)
    check(p.returncode==0 and p.stdout.startswith(b" Rome."),p.stderr.decode()[-600:])
    print("smoke",p.stdout.decode().strip())
    Path("build/isa/deployed").write_text(str(root)+"\n")
    print("PASS native deployment without compiler inputs or Python in the execution path")


if __name__=="__main__":
    main(sys.argv[1])
