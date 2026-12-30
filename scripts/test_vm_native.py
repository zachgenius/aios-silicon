"""Compare source execution with a source-free strict native archive deployment."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dataclasses import replace
from vm_choices import panel
from vm_study import BUILD, check, digest


def launch(cwd,program,requests,native,fail=None):
    env=dict(os.environ,AIOS_VM_ARCHIVE=str(int(native)))
    p=subprocess.run([str((BUILD/"run").resolve()),"gpu",str((BUILD/(program+".rvm")).resolve())],
                     cwd=cwd,input="\n".join(requests)+"\n",capture_output=True,text=True,env=env)
    if fail:
        check(p.returncode==1 and not p.stdout and fail in p.stderr and "vm submissions=" not in p.stderr,
              "incorrect rejection "+p.stderr)
        return
    check(p.returncode==0 and ("E50 strict_archive_hits=1" in p.stderr)==native,p.stderr)
    n=len(requests) if program=="choose" else 1
    check(f"vm submissions={n} waits={n}" in p.stderr.splitlines(),"dispatch drift")
    return [s.split(",") for s in p.stdout.splitlines()]


def main():
    for name in ("vm.metallib","vm.archive","run"):
        print(name,digest(BUILD/name))
    job=next(panel("ambiguity"))[0]
    cases=[job,replace(job,allowance=0,cap=0),replace(job,cap=2),job]
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        d=root/BUILD
        d.mkdir(parents=True)
        (root/"build/qwen").symlink_to(Path("build/qwen").resolve())
        for name in ("vm.metallib","vm.archive"):
            (d/name).symlink_to((BUILD/name).resolve())
        groups={"queens":["0 0 0 0 0","0 0 3 1 0"],"subset":["0 15 7 4 12 10 5"],
                "choose":[j.request() for j in cases]}
        for program,requests in groups.items():
            base=launch(".",program,requests,False)
            got=launch(tmp,program,requests,True)
            check(len(got)==len(requests) and got==base and all(r[2]=="1" for r in got),"archive drift")
            if program=="choose":
                for row,j in zip(got,cases):
                    j.verify(row)
                check(got[0][2:]==got[-1][2:],"stale state")
            print(program,"identical rows",len(got))
        launch(tmp,"queens",groups["queens"],False,"missing interpreter source")
        (d/"vm.archive").unlink()
        (d/"vm.archive").symlink_to(Path("build/qwen/qwen.archive").resolve())
        launch(tmp,"queens",groups["queens"],True,"strict VM pipeline unavailable")
        (d/"vm.metallib").unlink()
        launch(tmp,"queens",groups["queens"],True,"missing VM library")
    print("E50 PASS source-free strict replay, 7 rows, 3 rejections")


if __name__=="__main__":
    main()
