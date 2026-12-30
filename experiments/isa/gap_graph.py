"""E163. Inspect decoded graphs separately from the timing processes."""
import hashlib
from pathlib import Path
import re
import subprocess
import numpy as np
from causal_block import ROOT,env,record,prompt,check,digest
from perf_window import idle_required

EXE=Path("build/isa/gap")
NAMES=["aios","default","batch256","off16","off32","auto32"]


def fingerprint(exe=EXE):
    with Path("build/capture/perf/compare.gguf").open("rb") as f:
        sha=hashlib.file_digest(f,"sha256").hexdigest()
    check(sha=="0e5694b8d66c308be7ddb68a052acf3ede5151db6d4a2ef9879305d3b04ee89f","repack")
    print("BF16",sha,"aios",digest((ROOT/"window").read_bytes()),"external",digest(exe.read_bytes()))


def command(name,inspect=False,exe=EXE):
    settings=env("native")
    settings.pop("AIOS_INSPECT",None)
    if name=="aios":
        return [ROOT/"window","scores" if inspect else "generate"],settings
    settings["AIOS_EXTERNAL"]=name
    if inspect:settings["AIOS_INSPECT"]="1"
    return [exe],settings


def payload(name,tokens,k):
    if name=="aios":return record(tokens,k)
    return (f"{k} {len(tokens)} "+" ".join(map(str,tokens))+"\n").encode()


def placement(name,msg,inspect):
    if name=="aios":
        check("Apple M3 Max" in msg and "policy=native" in msg,"native placement")
        return
    fmt="f32" if name.endswith("32") else "f16"
    batch=256 if name=="batch256" or name.startswith("plain") else 512
    check("offloaded 29/29" in msg and f"K ({fmt})" in msg and f"V ({fmt})" in msg,"placement or cache")
    check(f"control {name} inspect={int(inspect)} batch={batch}" in msg and
          re.search(r"n_ubatch\s+= "+str(batch)+r"\b",msg),"batch")
    check(("kernel_flash_attn_ext" in msg)==(not name.startswith(("off","plain"))),"attention mode")
    print(name,"29/29",fmt,batch,"observer",inspect,"FA kernels","kernel_flash_attn_ext" in msg,
          "cast kernel","kernel_cpy_f32_f16" in msg)


def main():
    idle_required()
    fingerprint()
    tokens=prompt(4096)
    print("workload",digest(record(tokens,2)))
    for name in NAMES:
        cmd,settings=command(name,True)
        p=subprocess.run(cmd,env=settings,input=payload(name,tokens,2),capture_output=True,timeout=120)
        msg=p.stderr.decode()
        check(p.returncode==0,msg[-800:])
        placement(name,msg,True)
        if name!="aios":
            nodes=[s for s in msg.splitlines() if s.startswith("graph ")]
            for s in nodes:print(name,s)
            target="SOFT_MAX" if name.startswith("off") else "FLASH_ATTN_EXT"
            check(any(target in s and "calls=28 " in s for s in nodes),"attention mode")
        y=np.frombuffer(p.stdout,"<f4").reshape(2,151936).astype("f8")
        check(np.isfinite(y).all() and y.argmax(1).tolist()==[21718,13],"score or history")
        if name=="aios":ref=y
        print(name,"relative L2 vs AIOS",list(map(float,np.linalg.norm(y-ref,axis=1)/np.linalg.norm(ref,axis=1))),
              "max abs",float(abs(y-ref).max()),"argmax",y.argmax(1).tolist())
    print("PASS inspected first decode graph and two complete vocabulary rows at identical histories")


if __name__=="__main__":
    main()
