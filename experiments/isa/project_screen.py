"""E172. Test 32x32 BF16 traversal and loop hints in the frozen fused deployment."""
from contextlib import ExitStack
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import numpy as np
from attention_verify import IMAGE,settings,prompt,record,check,digest
from causal_pack import GRAPH,compile_one,save
from perf_window import idle_required

ROOT=Path("build/isa/projection-choice")
KEY="squareFragments"
CHOICE=int(Path("build/isa/attention-choice").read_text())
NAMES=("stock","rows4","quad","stripe","unroll1","unroll4")


def variants():
    src=(GRAPH/"window.metal").read_text().replace("BLOCK(squareFragments,","BLOCK(probe,")
    before="uint g=i/32,row=g/(z.m/(C*16))*R*16,col=g%(z.m/(C*16))*C*16;"
    hint="#pragma clang loop unroll_count(2)"
    check(src.count(before)==1 and src.count(hint)==1,"unexpected template")
    for name,height,width in (("rows4",4,1),("quad",2,2),("stripe",8,4)):
        # Reorder whole output tiles. Leave the reduction sequence and
        # both buffers unchanged. Fall back on incomplete groups.
        after=before+f"""
        constexpr uint H={height},W={width};
        uint cols=z.m/(C*16);
        if(z.rows%(R*16*H)==0 && cols%W==0){{
            uint panel=g/(H*W),sub=g%(H*W);
            row=(panel/(cols/W)*H+sub/W)*R*16;
            col=(panel%(cols/W)*W+sub%W)*C*16;
        }}"""
        yield name,src.replace(before,after)
    for count in (1,4):
        yield f"unroll{count}",src.replace(hint,f"#pragma clang loop unroll_count({count})")


def stage():
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="projection-")).resolve()
    dirs={"stock":IMAGE}
    for name,src in variants():
        dest=root/name
        dest.mkdir()
        for p in IMAGE.iterdir():
            if p.stem!=KEY and (p.name in ("data.bin","manifest.json","window") or
                                p.suffix in (".archive",".metallib")):
                (dest/p.name).hardlink_to(p)
        save(dest,KEY,compile_one(src))
        dirs[name]=dest
    return dirs


def main():
    idle_required()
    dirs=stage()
    print("host",digest((IMAGE/"window").read_bytes()),"slice",CHOICE)
    env=settings(CHOICE)
    rng=np.random.default_rng(172)
    data=record(prompt(1024),4)+record(rng.integers(1,115000,256).tolist(),4)
    truth=None
    for name,path in dirs.items():
        raw=subprocess.check_output([path/"window","scores"],env=env,input=data,timeout=90)
        check(len(raw)==8*151936*4 and np.isfinite(np.frombuffer(raw,"<f4")).all(),"scores")
        if truth is None:truth=raw
        check(raw==truth,"projection drift "+name)
        print("exact",name,digest((path/(KEY+".archive")).read_bytes()),digest(raw))
    data=record(prompt(2048),1)
    print("request",digest(data))
    with ExitStack() as ctx:
        jobs={name:ctx.enter_context(subprocess.Popen([path/"window","generate"],env=env,
              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)) for name,path in dirs.items()}
        results={key:[] for key in jobs}
        for j in range(-1,6):
            idle_required()
            for i in (0,1,5,2,4,3):
                name=NAMES[(j+i)%6]
                p=jobs[name]
                p.stdin.write(data)
                p.stdin.flush()
                f=p.stdout.readline().split()
                check(list(map(int,f[:3]))==[2048,1,8] and f[7:]==[b"21718"],"reply")
                wall,gpu=map(float,(f[3],f[5]))
                check(0<gpu<=wall,"timer")
                print("trial",j,name,wall,gpu)
                if j>=0:results[name].append((wall,gpu))
        for name,p in jobs.items():
            p.stdin.close()
            check(p.wait(timeout=30)==0 and p.stderr.read().count(b"online calls=217\n")==7,"worker")
    idle_required()
    for name,rows in results.items():
        print("median wall and GPU",name,*map(median,zip(*rows)))
    # Confirm the strongest alternative even if stock won the screen.
    alt=min(NAMES[1:],key=lambda name:median(x[1] for x in results[name]))
    ROOT.write_text(str(dirs[alt])+"\n")
    print("selected by median GPU",alt)
    print("PASS 8 exact vocabulary rows each, 36 balanced requests and six warmups")


if __name__=="__main__":
    main()
