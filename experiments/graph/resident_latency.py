"""E392 live client. The only inference code is in the original resident workers."""
from contextlib import ExitStack,contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns,sleep
import json
import os
import subprocess
import sys

from phase_check import check,digest,image,logs
from match35_check import EXE,MODEL,ask,cases,report_log

PINS={
    "base":"0551306bbeb7e346f9ea316ccc0a9c9c6375a0e4df33ee907fcf7311a977ca92",
    "timeline":"72856ab7406204505ec1c6f08fa19335c8a51bcc5d91b7c700466f996f62b519",
    "llama":"3ddff0cb12e359d8a1f2dc60fe78539de233c7ef775295e6ad05105a928b1971",
    "chain":"4dca8813793cdd51ff1eee4170a0f344d85eec62d62c82d333595e077ecc7e92",
    "old":"03ec1da7da6c14e779d492891e47d141be1e559abdc08892d169c2584d05b3fc",
}
PINS["sample"]=PINS["split"]=PINS["timeline"]


def config(mode):
    if mode=="paired":return "paired","base"
    if mode=="chain":return "chain","base"
    if mode=="old":return "chain","sample"
    return "narrow",mode


def prepare(external=False):
    check(sys.flags.isolated and sys.flags.no_site,"use isolated client")
    root=image("narrow")
    for name,expected in [("data.bin","e61d70a6d941e0ac1b1d9bca76926b8e9d7295ea33242a2646773b8ab5b3062c"),
                          ("step.inc","74ffacccdc4555ca498a150b82091f9a06d6ccc50859cd99859cc1d455dd2bc4")]:
        actual=digest(root/name)
        check(actual==expected,"image drift "+name)
        print(name,actual)
    if external:
        value=digest(MODEL)
        check(value=="fa49d3e10c862b249af8daed62cf22e5772b1e4f8ccd0dfeaaf70051563254b8","GGUF drift")
        print("comparison export",value)
        print(subprocess.check_output(["llama-cli","--version"],stderr=subprocess.STDOUT,
                                      text=True).strip()[-220:])
    return cases()


@contextmanager
def pool(panel,modes,*,hold=None):
    # One private log per process. Phase samples are resolved at EOF, not
    # between requests. Update the returned lists only after all workers exit.
    with TemporaryDirectory() as tmp,ExitStack() as stack:
        workers=[]
        files=[]
        records=[[] for _ in modes]
        for i,mode in enumerate(modes):
            env=os.environ.copy()
            if mode=="llama":
                cmd=[EXE.resolve(),MODEL.resolve(),"default"]
            else:
                key,probe=config(mode)
                cmd=[image(key)/("generate" if probe=="base" else "phase")]
                if probe!="base":env["AIOS_PHASE"]=probe
            expected=PINS[mode]
            if hold is not None:
                check(mode in ("base","timeline") and len(modes)==1,"isolated AIOS residency worker")
                env["AIOS_HOLD"]=hold
                exe=cmd[0].with_name("hold_"+cmd[0].name)
                expected=json.loads((exe.parent/"hold_verified.json").read_text())[exe.name]
                cmd=[exe]
            binary=digest(cmd[0])
            check(binary==expected,"worker changed "+mode)
            print("worker",i,mode,binary)
            path=Path(tmp)/str(i)
            files.append(path)
            stream=stack.enter_context(path.open("wb"))
            workers.append(stack.enter_context(subprocess.Popen(cmd,cwd="/",env=env,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stream)))

        def issue(i,prefix,n,k,*,held=False):
            check(len(records[i])<64,"worker limit")
            group="held" if held else (n,59 if n==6 else 1)
            name,ids,gold=panel[group][prefix]
            check(len(ids)==n,"prompt length")
            check(k>0 and k<=len(gold) and n+k-1<=64,"request limit")
            row=name,ids,gold[:k]
            label="default" if modes[i]=="llama" else "compact"
            out,times=ask({label:workers[i]},label,row)
            check(out==row[2],"greedy IDs "+str((i,name,n,k)))
            values=times[:3]
            records[i].append((n,k,k,values))
            return values

        try:
            # Launch latency is excluded. Warm each worker with a verified request.
            for i in reversed(range(len(modes))):issue(i,1,6,1)
            yield issue
        finally:
            for p in workers:p.stdin.close()
            for i,p in enumerate(workers):
                if p.wait(timeout=90):
                    print("failure",modes[i],files[i].read_text()[-550:])
        for i,(mode,rows) in enumerate(zip(modes,records,strict=True)):
            check(workers[i].returncode==0,"worker completion")
            if mode=="llama":
                report_log(files[i],True)
            else:
                expected=[(n,k,k,t[2]) for n,k,_,t in rows]
                lines=files[i].read_text().splitlines()
                if hold is not None:
                    detail=next(s for s in lines if s.startswith("residency "))
                    count={"off":0,"buffers":6,"commands":13,"both":19,"queue":6,"renew":6}[hold]
                    check(detail.split()[:4]==["residency",hold,"allocations",str(count)],
                          "residency configuration")
                    print(detail)
                key,probe=config(mode)
                phases=logs(lines,key,probe,expected)
                if probe in ("timeline","sample"):
                    for row,phase in zip(rows,phases,strict=True):
                        row[3].extend(phase)
            print("checked",i,mode,"requests",len(rows),"IDs",sum(row[1] for row in rows))
        print("end load",os.getloadavg())


def window(issue,prefix,deadline,peers,work,outputs,*,repeat_delay=0):
    # Hold the target and its previous request fixed. The following
    # request uses a different prefix and a fully reset bank.
    setup=issue(0,1-prefix,32,1)
    start=perf_counter_ns()
    intervening=[issue(i,1-prefix,6,work) for i in peers]
    busy=(perf_counter_ns()-start)/1e6
    if busy<deadline:sleep((deadline-busy)/1000)
    elapsed=(perf_counter_ns()-start)/1e6
    first=issue(0,prefix,6,outputs)
    start=perf_counter_ns()
    if repeat_delay:sleep(repeat_delay/1000)
    repeat_ms=(perf_counter_ns()-start)/1e6
    second=issue(0,1-prefix,6,outputs)
    return dict(prefix=prefix,deadline=deadline,elapsed=elapsed,busy=busy,peers=peers,repeat_ms=repeat_ms,
                work=work,outputs=outputs,setup=setup,other=intervening,first=first,second=second)


def emit(rows):
    for row in rows:print("observation",json.dumps(row,allow_nan=False,separators=(",",":")))
