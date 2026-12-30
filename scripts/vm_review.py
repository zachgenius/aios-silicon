"""Check the retained RVM1 study against the source programs and E40, offline."""
from hashlib import sha256
from pathlib import Path
import re
from struct import pack, unpack

from qwen_quant import trace, single
from vm_study import VM, assemble, check, digest


def image(name):
    return sha256(assemble((VM / "programs" / (name+".asm")).read_text())).hexdigest()


def review(core, portable, neural, refs):
    artifacts = [s for s in core if s.startswith("artifact ")]
    paths = ["build/vm/run", "build/vm/runtime.metal", str(VM/"assemble.py"), str(VM/"ops.inc")]
    check(len(artifacts)==4, "artifact count")
    for s, path in zip(artifacts, paths):
        check(re.fullmatch("artifact "+re.escape(path)+" [0-9a-f]{64}",s), "bad fingerprint")
        if path.startswith("experiments/"):
            check(s.endswith(digest(Path(path))), "assembler or ISA changed")
    for lines in (neural,portable):
        check([s for s in lines if s.startswith("artifact ")]==artifacts,"engine drift")
    check(single(core,"Source ")==single(neural,"Source "), "unmatched source")
    for lines in (core,portable):
        check(single(lines,"vm submissions=")=="vm submissions=1 waits=1","symbolic submissions")
    check("subset "+image("subset") in core,"subset image")
    check(single(core,"subset PASS ")=="subset PASS requests=2032 witnesses 176 backs 62992 steps 1091360",
          "subset work")
    check(single(core,"controls PASS ")=="controls PASS assembly 13 images 15 bad_requests 5 faults 7",
          "fault controls")
    check(single(portable,"queens ")=="queens "+image("queens"), "queens image")
    check(single(portable,"E44 PASS ").startswith("E44 PASS inputs=625 invalid=2 repeat=1 counts [594, 30, 1] "),
          "placements")
    check(single(portable,"free result,").endswith(",0,0,2,2413,3142"),"free board")
    check(single(neural,"pair ")==f"pair {image('pair')} budget {image('budget')}","model images")
    check([s for s in neural if s.startswith("vm submissions=")]==
          ["vm submissions=48 waits=48","vm submissions=6 waits=6"],"model submissions")
    check(single(neural,"neural PASS ")=="neural PASS pairs=48 live_cpu=4 allowances=6 call_faults=2 rejected=3",
          "model controls")
    rows = [s.split(",") for s in neural if s.startswith("result,")]
    check(len(refs)==len(rows)==48,"pair count")
    total = 0
    for i,(ref,row) in enumerate(zip(refs,rows)):
        work = int(ref[4])+int(ref[5])
        total += work
        scores = list(map(float,ref[18:26]))
        def score(code):
            return unpack("<f",pack("<f",scores[code//4]+scores[4+code%4]))[0]
        winner = max((c for c in range(16) if c//4!=c%4), key=score)
        check(row[:3]==["result",str(i),"1"] and 0<int(row[3])<=768 and row[4:6]==["0","0"],
              "pair status")
        check(winner==int(ref[28][0],16) and row[6:]==["3",str(work),"1",str(winner),*ref[18:26]],
              f"pair {i} winner, work or logits")
    check(total==978,"total forwards")
    probes = [s.split() for s in neural if s.startswith("budget ")]
    expected = [(0,0,0,4,4),(10,2,10,4,3),(11,1,11,2,4),(20,1,11,2,4),(21,3,21,2,3),(0,0,0,4,4)]
    check(len(probes)==len(expected),"allowance panel")
    for i,((_,cap,data),(limit,mask,work,a,b)) in enumerate(zip(probes,expected)):
        row = data.split(",")
        check(int(cap)==limit and row[:3]==["result",str(i),"1"] and 0<int(row[3])<=128,"probe")
        check(list(map(int,row[4:11]))==[0,0,mask,work,2,a,b],"allowance or abstention")
        scores = (refs[4][18:22] if mask&1 else ["0"]*4)+(refs[4][22:26] if mask&2 else ["0"]*4)
        check(row[11:]==scores,"stale score")
    check(probes[0][2].split(",")[2:]==probes[-1][2].split(",")[2:],"reuse")


def main():
    core, portable, neural = [trace(f"results/2026-12-23-vm-{s}.txt")
                              for s in ("core","portability","neural")]
    refs = [s.split(",") for s in trace("results/2026-12-22-tool-pairs.txt") if s.startswith("pair,")]
    review(core,portable,neural,refs)
    for prefix in ("artifact ", "result,", "budget 0 ", "budget 21 ", "neural PASS "):
        damaged = neural.copy()
        i = next(j for j,s in enumerate(damaged) if s.startswith(prefix))
        damaged[i] += "1"
        try:
            review(core,portable,damaged,refs)
        except ValueError:
            continue
        raise ValueError("missed mutation "+prefix)
    print("RVM1 review PASS four images, engine fingerprints, 48 winners, 384 score strings,"
          " 978 forwards, six allowances, five damaged records rejected")


if __name__=="__main__":
    main()
