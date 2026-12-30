"""E409. Fresh process through first result, then sample idle Darwin memory."""
from pathlib import Path
from time import perf_counter_ns
import ctypes
import json
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_time import verify
from one_check import ONE,ROOT,LIVE,ask,PANEL,check
from branch_matrix_probe import probe


def memory(pid):
    # Darwin rusage_info_v0: uuid followed by 10 uint64 fields. The sixth,
    # seventh and eighth fields report wired, resident and physical footprint.
    lib=ctypes.CDLL("/usr/lib/libproc.dylib",use_errno=True)
    usage=lib.proc_pid_rusage
    usage.argtypes=(ctypes.c_int,ctypes.c_int,ctypes.c_void_p)
    usage.restype=ctypes.c_int
    info=(ctypes.c_uint64*12)()
    check(usage(pid,0,ctypes.byref(info))==0 and min(info[8:10])>0,"process memory")
    return list(info[8:10])


def artifact(one):
    root=ONE if one else ROOT
    # The loader opens the Metal library and binary archive for each pipeline.
    names={"choose","advance","fork_rank","branch_pick0","branch_pick1"}
    for name,prefix in (("manifest","op"),("sequence","seq"),("step","step"),
                        ("tile","tile"),("depth","depth"),("branch_reg","branch_reg"),
                        ("branch_mm","branch_mm")):
        data=json.loads((root/(name+".json")).read_text())
        names.update(prefix+str(i) for i in range(len(data["archives"])))
    files=["data.bin"]
    if not one:
        files.append("panel.bin")
        # E408 substitutes these three libraries, keeping only the original head.
        names.difference_update(("branch_mm0","branch_mm1","branch_mm2"))
        names.update(("panel0","panel1","panel2"))
    weight=sum((root/f).stat().st_size for f in files)
    files.append("branch_pick_generate" if one else "panel_generate")
    files.extend(name+ext for name in names for ext in (".metallib",".archive"))
    return weight,sum((root/f).stat().st_size for f in files),len(files)


def main():
    verify()
    for mode in ("one","panel"):
        print("artifact",mode,*artifact(mode=="one"))
    if not probe():
        print("DEFERRED unstable E400 control")
        return
    panel=json.loads(PANEL.read_text())
    row=panel["branches"][0]
    gold=None
    for r in range(4):
        for mode in (("panel","one") if r%2 else ("one","panel")):
            path=ROOT/(LIVE if mode=="one" else "panel_generate")
            start=perf_counter_ns()
            with subprocess.Popen([path],cwd="/",stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE) as p:
                out,t,_=ask(p,*row)
                wall=(perf_counter_ns()-start)/1e6
                rss,foot=memory(p.pid)
                if gold is None:gold=out
                check(out==gold,"first response")
                p.stdin.close()
                log=p.stderr.read().decode()
                check(p.wait(timeout=60)==0 and "jobs=1 submissions=1 waits=1" in log,"startup")
            print("launch",r,mode,wall,t[1],rss,foot)
    print("PASS eight fresh processes")


if __name__=="__main__":
    main()
