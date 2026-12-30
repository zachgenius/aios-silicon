"""Link and check a standalone indirect Metal text generator without site packages."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(Path("build/capture/hybrid-vector").read_text().strip()).resolve()
EXE = ROOT/"generate"
# Frozen IDs from the two E335 upstream dynamic-cache traces.
CASES = [([760,6511,314,14898,369],[21047,13,198,760,220,17,15,16]),
         ([760,6511,314,6124,369],[25358,11,321,279,6511,314,279,3516])]


def check(ok,what):
    if not ok:
        raise ValueError(what)


def link(root=ROOT,*,scheduled=False,audit=False,tile=False,pair_cost=False,sequence=False,dump=False,step=False,phase=False,residency=False,fork=False,rank=False,sibling=None,branch_meter=False,branch_pick=None,branch_panel=None):
    flags = ["-DAIOS_HYBRID_SCHEDULE"] if scheduled else []
    if pair_cost:
        check(audit and tile,"paired probe requires audit and tile")
        flags.append("-DAIOS_PAIR_COST")
    if audit:
        check(scheduled,"audit requires schedule")
        flags.append("-DAIOS_HYBRID_AUDIT")
    exe = root/("audit" if audit else "generate")
    spec = json.loads((root/"resident.json").read_text())
    meta = json.loads((root/"manifest.json").read_text())
    public = [v for v in spec["outputs"] if not v["state"]]
    check(len(spec["inputs"])==1 and spec["inputs"][0]["dtype"]=="int64" and
          spec["inputs"][0]["bytes"]==8 and public[0]["dtype"]=="float32" and
          public[0]["shape"][:2]==[1,1] and len(public[0]["shape"])==3,"text signature")
    check(meta["optimization"]=="resident replay" and meta["simd_kernels"],"replay build")
    archives = {f"op{i}":h for i,h in enumerate(meta["archives"])}
    archives.update(meta["controls"])
    if tile:
        check(scheduled,"tile requires prompt schedule")
        info = json.loads((root/"tile.json").read_text())
        check(sha256((root/"tile.inc").read_bytes()).hexdigest()==info["source"],"tile schedule")
        if info.get("verify"):
            check(audit and info["width"] in (2,4),"verification requires a separate audit host")
            flags.append("-DAIOS_VERIFY")
        else:
            flags.append("-DAIOS_HYBRID_TILE")
        if not info.get("verify") and "finishThreads=" not in (root/"tile.inc").read_text():
            flags.append("-DAIOS_TILE_FULL_BANKS")
        archives.update({f"tile{i}":h for i,h in enumerate(info["archives"])})
    if sequence:
        check(tile and not pair_cost and not info.get("verify"),"sequence requires prompt image")
        info=json.loads((root/"sequence.json").read_text())
        check(sha256((root/"sequence.inc").read_bytes()).hexdigest()==info["source"],"sequence schedule")
        flags.append("-DAIOS_SEQUENCE")
        archives.update({f"seq{i}":h for i,h in enumerate(info["archives"])})
    if step:
        check(sequence,"feedback step requires sequence image")
        info=json.loads((root/"step.json").read_text())
        check(sha256((root/"step.inc").read_bytes()).hexdigest()==info["source"],"feedback schedule")
        flags.append("-DAIOS_STEP_PROGRAM")
        archives.update({f"step{i}":h for i,h in enumerate(info["archives"])})
    if dump:
        check(audit,"snapshot requires audit")
        flags.append("-DAIOS_SEQUENCE_DUMP")
        exe=root/"dump"
    if phase:
        check(step and not dump,"phase requires step and compact responses")
        flags.append("-DAIOS_PHASE_METER")
        exe=root/("phase_audit" if audit else "phase")
    if residency:
        check(step and not dump and (not audit or phase),"residency probe requires compiled step")
        flags.append("-DAIOS_RESIDENCY_TEST")
        exe=exe.with_name("hold_"+exe.name)
    check(not rank or fork,"ranking requires a fork")
    if rank:
        flags.append("-DAIOS_RANK")
    if fork:
        check(step and not (phase or residency or pair_cost) and audit==dump,"fork worker modes")
        flags.append("-DAIOS_FORK")
        exe=root/(("rank_" if rank else "fork_")+("dump" if dump else "generate"))
    if sibling is not None:
        patched=sibling in ("branch_mm","branch_reg","branch_width")
        check(rank and (patched or sibling in ("shared","separate","depth","lean","halt")),"sibling mode")
        label=sibling if sibling in ("depth","lean") else "sibling"
        if patched:
            combined=sibling=="branch_width"
            for mode in (("branch_reg","branch_mm") if combined else (sibling,)):
                patch=json.loads((root/(mode+".json")).read_text())
                for field,name in (("base","depth.json"),("source",mode+".inc")):
                    check(sha256((root/name).read_bytes()).hexdigest()==patch[field],"projection table")
                archives.update({f"{mode}{j}":h for j,h in enumerate(patch["archives"])})
            header="branch_width.hpp" if combined else sibling+".inc"
            flags.append(f'-DAIOS_BRANCH_PATCH="{header}"')
            if combined:flags.append("-DAIOS_WIDTH_POLICY")
            label="depth"
        if sibling=="halt":
            label="lean"
            flags.append("-DAIOS_HALT")
        info=json.loads((root/(label+".json")).read_text())
        for key in ("step","source"):
            path=root/("step.inc" if key=="step" else label+".inc")
            check(sha256(path.read_bytes()).hexdigest()==info[key],"sibling schedule")
        archives.update({f"{label}{i}":h for i,h in enumerate(info["archives"])})
        flags.append("-DAIOS_"+label.upper())
        if label=="lean":flags.append("-DAIOS_DEPTH")
        if sibling=="separate":
            flags.append("-DAIOS_SEPARATE")
        exe=root/(sibling+("_dump" if dump else "_generate"))
    if branch_pick:
        check(sibling=="branch_width","selection requires width program")
        flags.append("-DAIOS_BRANCH_PICK")
        archives.update(branch_pick)
        exe=root/("branch_pick_dump" if dump else "branch_pick_generate")
    if branch_panel:
        check(branch_pick and not branch_meter,"panel requires unmetered parallel selection")
        flags.append("-DAIOS_BRANCH_PANEL")
        archives.update(branch_panel)
        exe=root/("panel_dump" if dump else "panel_generate")
    if branch_meter:
        check(sibling=="branch_width","branch meter requires width policy")
        flags.append("-DAIOS_BRANCH_METER")
        meter="pick_meter" if branch_pick else "branch_meter"
        exe=root/(meter+("_dump" if dump else "_generate"))
    for k,h in archives.items():
        check(sha256((root/(k+".archive")).read_bytes()).hexdigest()==h,"archive "+k)
    subprocess.run(["xcrun","clang++","-std=c++20","-O2",*flags,"-ffp-contract=off","-fobjc-arc",
                    "-framework","Metal","-framework","Foundation","-iquote",root,
                    Path(__file__).with_name("hybrid.mm"),"-o",exe],check=True,timeout=120)
    deps = subprocess.check_output(["otool","-L",exe],text=True).lower()
    check(not any(k in deps for k in ("libtorch","libpython","mlx.","coreml","accelerate.framework",
                                      "onnxruntime")) and b"newLibraryWithSource:" not in exe.read_bytes(),
          "runtime dependency")
    print("host",sha256(exe.read_bytes()).hexdigest(),"weights",meta["weights_sha256"],
          "SIMD kernels",len(meta["simd_kernels"]),"archives",len(archives))


def packet(ids,limit,interval=64,eos=248044):
    return struct.pack("<4I",interval,len(ids),limit,eos)+struct.pack(f"<{len(ids)}I",*ids)


def run(rows,exe=EXE):
    data = b"".join(packet(*args) for args in rows)
    p = subprocess.run([exe],cwd="/",input=data,capture_output=True,timeout=180)
    print(p.stderr.decode().strip())
    check(p.returncode==0,"execution")
    lines = p.stdout.decode().splitlines()
    check(len(lines)==len(rows),"response count")
    results = []
    for line,args in zip(lines,rows):
        n,pos,ms,gpu,*tokens = line.split()
        ids,limit,interval,eos = args
        out = list(map(int,tokens))
        steps = len(ids)+len(out)-1
        check(0<len(out)<=limit and (len(out)==limit or out[-1]==eos) and eos not in out[:-1],"EOS")
        check(int(pos)==steps and int(n)==(steps+interval-1)//interval,"command counts")
        results.append((out,float(ms),float(gpu)))
    return results


if __name__=="__main__":
    check(sys.flags.no_site and sys.flags.isolated,"use python3 -I -S")
    link()
    (a,x),(b,y) = CASES
    rows = [(a,8,64,248044),(b,8,1,248044),(a,8,3,x[1]),(b,8,64,y[0]),
            (b,8,64,248044),(a,8,1,248044),(a,8,64,248044)]
    for (out,_,_),gold in zip(run(rows),[x,y,x[:2],y[:1],y,x,x],strict=True):
        check(out==gold,f"token mismatch {out} vs {gold}")
        print("verified",out)
    for bad,msg in [(packet(a,61),"request bounds"),(packet(a,2,0),"request bounds"),
                    (packet([248320],1),"token out of range"),(packet(a,2)[:-1],"truncated prompt"),
                    (packet(a,1)+packet([7],64,1),"submission limit")]:
        p = subprocess.run([EXE],cwd="/",input=bad,capture_output=True,timeout=90)
        check(p.returncode==1 and msg in p.stderr.decode(),"bad input "+msg)
    print("PASS greedy feedback, one submission, two early EOS stops, independent resets and five rejections")
