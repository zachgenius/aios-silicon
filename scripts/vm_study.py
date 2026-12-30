"""RVM1 correctness checks. Run from the repository root via scripts/trace.sh."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import qwen_exact
import qwen_tools
from qwen import check
from qwen_reason import tasks

VM = Path("experiments/vm")
BUILD = Path("build/vm")
sys.path.insert(0, str(VM))
from assemble import assemble


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint():
    for path in [BUILD/"run", BUILD/"runtime.metal", VM/"assemble.py", VM/"ops.inc"]:
        print("artifact", path, digest(path))


def invoke(image, rows, mode="check", status=0, log=False):
    proc = subprocess.run([str(BUILD/"run"),mode,str(image)], text=True,
                          input="\n".join(rows)+"\n", capture_output=True)
    check(proc.returncode == status, f"{image} returned {proc.returncode}: {proc.stderr} {proc.stdout[:200]}")
    if log:
        print(proc.stderr.strip())
    if status == 1:
        check(not proc.stdout and "vm: " in proc.stderr and "vm submissions" not in proc.stderr,
              "expected admission rejection")
        return
    if mode != "cpu":
        n = len(rows) if "\t" in rows[0] else 1
        check(f"vm submissions={n} waits={n}" in proc.stderr.splitlines(), "submission accounting")
    outputs = [line.split(",") for line in proc.stdout.splitlines()]
    check(len(outputs)==len(rows), "wrong request count")
    for i, row in enumerate(outputs):
        check(row[:2] == ["result",str(i)] and len(row)==9+int(row[8])+(8 if "\t" in rows[i] else 0),
              "bad result width or identity")
    return outputs


def symbolic():
    evidence = Path("results/2026-12-22-subset-exact.txt")
    qwen_exact.review(evidence)
    jobs = [(a,t) for name in ("subsets","reserve") for a,t,_ in tasks(name)]
    for a in ([1,2,4,8,16], [99]*5, [1]*5, [2,3,5,7,12]):
        jobs.extend((a,t) for t in range(496))
    rows = ["0 "+" ".join(map(str,[t,*a])) for a,t in jobs]
    words = [int(l.split(",")[-1],16) for l in evidence.read_text().splitlines() if l.startswith("exact,")]
    check(len(rows)==len(words)==2032,"E39 size")
    path = BUILD/"subset.rvm"
    print("subset",digest(path))
    result = invoke(path,rows,log=True)
    for row, word in zip(result,words):
        expected = [i for i in range(32) if word & (1<<i)]
        # 5 setup ops, 31 internal nodes costing 12 each, 32 leaves
        # costing 5 each and an additional emit for each witness.
        check(list(map(int,row[2:]))==[1,537+len(expected),5,31,0,0,len(expected),*expected],
              f"subset mismatch at {row[1]} {row}")
    print("subset PASS requests=2032 witnesses",sum(m.bit_count() for m in words),
          "backs",sum(int(r[5]) for r in result),"steps",sum(int(r[3]) for r in result))
    print("result digest", hashlib.sha256(repr(result).encode()).hexdigest())


def controls():
    invalid = ["", ".limits 0 4097 0 0 0\nhalt", ".limits 0 1 9 0 0\nhalt",
               ".limits 0 1 0 65 0\nhalt", ".limits 0 1 0 0 3\nhalt"]
    header = ".limits 0 10 1 1 0\n"
    invalid.extend(header+s for s in ("typo","emit r32","loop:\nloop:\nhalt","jump absent",
                                      "li r0 4294967296","score r0 0 0","halt r0","halt\nend:"))
    for source in invalid:
        try:
            assemble(source)
        except ValueError:
            continue
        raise ValueError("accepted invalid assembly")
    with TemporaryDirectory() as tmp:
        file = Path(tmp)/"test.rvm"
        good = assemble(header+"li r0 1\nemit r0\nhalt")
        bad = [good[:-1],good+b"x",good[:-1]+bytes([good[-1]^1])]
        # Rehash bad instructions to exercise validation past the checksum.
        for index,value in ((0,0),(1,2),(2,999),(3,33),(4,0),(5,9),(6,65),(7,3),
                            (8,255),(9,32),(11,1),(8,10)):
            body = bytearray(good[:-32])
            struct.pack_into("<I",body,index*4,value)
            bad.append(body+hashlib.sha256(body).digest())
        for image in bad:
            file.write_bytes(image)
            invoke(file,["0"],status=1)
        file.write_bytes(good)
        for text in ("-1","129","0 1","0\tbad","0x1"):
            invoke(file,[text],status=1)
        faults = [(2,"li r0 9\nemit r0\nloop:\njump loop"), (3,"x:\nfork x\njump x"),
                  (4,"emit r0\nemit r0"),(5,"input r1 r0"),(5,"li r0 32\nget r1 r0"),
                  (6,"li r0 1"),(9,"li r1 2139095040\nfadd r0 r1 r1")]
        for expected, code in faults:
            file.write_bytes(assemble(header+code))
            row = invoke(file,["0"],status=2)[0]
            check(int(row[2])==expected and int(row[8])==0,"unhandled fault or partial output")
        file.write_bytes(assemble(".limits 0 5 0 1 0\nli r0 1\nsub r1 r1 r0\nmul r1 r1 r1\nemit r1\nhalt"))
        check(invoke(file,["0"])[0][2:]==["1","5","0","0","0","0","1","1"],"exact fuel or wrap")
        print("controls PASS assembly",len(invalid),"images",len(bad),"bad_requests 5 faults",len(faults))


def neural():
    panel = Path("results/2026-12-22-tool-pairs.txt")
    with redirect_stdout(io.StringIO()):
        qwen_tools.review(panel)
    kits = [l.split("\t") for l in Path("experiments/qwen/kits.tsv").read_text().splitlines()]
    refs = [l.split(",") for l in panel.read_text().splitlines() if l.startswith("pair,")]
    def request(ref, allowance):
        g,style,i = map(int,ref[1:4])
        questions = ["To "+kits[4*g+k][2+v]+", I would use a"
                     for k,v in [(i,int(style==1)),((i+1)%4,int(style!=0))]]
        return "\t".join([" ".join([str(allowance),*ref[6:10]]),*questions])
    path = BUILD/"pair.rvm"
    print("pair",digest(path),"budget",digest(BUILD/"budget.rvm"))
    rows = [request(ref,128) for ref in refs]
    result = invoke(path,rows,"gpu",log=True)
    for ref, row in zip(refs,result):
        n = int(ref[4])+int(ref[5])
        check(row[2]=="1" and list(map(int,row[6:10]))==[3,n,1,int(ref[28][0],16)],"pair mismatch")
        check(row[10:]==ref[18:26],"saved logits changed")
        print(",".join(row))
    sample = [k for k,r in enumerate(refs) if r[2:4]==["1","0"]]
    arm = invoke(path,[rows[k] for k in sample],"cpu")
    for r,i in zip(arm,sample):
        check(r[2:10]==result[i][2:10] and
              all(abs(float(x)-float(y))<.001 for x,y in zip(r[10:],result[i][10:])), "CPU drift")
    first = refs[4]
    n,m = map(int,first[4:6])
    check(n>m,"need different lengths")
    limits = [0,m,n,n+m-1,n+m,0]
    probe = invoke(BUILD/"budget.rvm",[request(first,k) for k in limits],"check",log=True)
    for cap,row in zip(limits,probe):
        mask,work=0,0
        values=[]
        for j,size in enumerate((n,m)):
            if work+size<=cap:
                work+=size
                mask|=1<<j
                values.append(max(range(4),key=lambda i:float(first[18+4*j+i])))
            else:
                values.append(4)
            expected = first[18+j*4:22+j*4] if mask & (1<<j) else ["0"]*4
            check(row[11+j*4:15+j*4]==expected,"skipped or stale logits")
        check(row[2]=="1" and list(map(int,row[6:11]))==[mask,work,2,*values],"budget mismatch")
        print("budget",cap,",".join(row))
    check(probe[0][2:]==probe[-1][2:],"A/B/A isolation")
    forced = invoke(path,[request(first,n)],status=2)[0]
    check(forced[2]=="8" and list(map(int,forced[6:9]))==[1,n,0],"forced overrun")
    with TemporaryDirectory() as tmp:
        bad = Path(tmp)/"order.rvm"
        bad.write_bytes(assemble(".limits 4 6 0 1 2\nscore r0 1 0\nemit r0\nscore r0 0 0\nhalt"))
        fault = invoke(bad,[request(first,128)],status=2)[0]
        check(fault[2]=="7" and list(map(int,fault[6:9]))==[2,m,0],"reused model slot")
    for bad in (rows[0].replace(refs[0][6],"151669"),rows[0].split("\t")[0]+"\t"+" x"*80+"\t"+" y"*50,
                rows[0].split("\t")[0]+"\t<|im_end|>\tx"):
        invoke(path,[bad],status=1)
    print("neural PASS pairs=48 live_cpu=4 allowances=6 call_faults=2 rejected=3")


if __name__ == "__main__":
    fingerprint()
    if sys.argv[1:] == ["core"]:
        symbolic()
        controls()
    elif sys.argv[1:] == ["neural"]:
        neural()
    else:
        raise SystemExit("expected core or neural")
