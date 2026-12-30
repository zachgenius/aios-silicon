"""Recompute correctness counts from retained traces without loading weights."""
from pathlib import Path
import re


def check(ok):
    if not ok:
        raise ValueError("trace invariant failed")


def read(name):
    lines=Path(f"results/2026-12-23-aot-{name}.txt").read_text().splitlines()
    check("Clean working tree" in lines and lines[-1]=="Suite exit=0" and
          re.fullmatch("Source [a-f0-9]{40}",lines[1]))
    print(name,lines[1])
    return "\n".join(lines)


def review():
    for name in ["compare","compare-generalized"]:
        text=read(name)
        rows=re.findall(r"^exact prompt=(\d+) limit=(\d+) decisions=(\d+) logits=(\d+) cpu=(\d) worst_relative=(\S+)",text,re.M)
        check(len(rows)==6 and "PASS six standalone files" in text and "PASS old schedule" in text)
        check([int(r[2]) for r in rows]==[12,13,7,1,64,12])
        for p,n,d,count,cpu,worst in rows:
            check(int(n)+int(p)<=128 and int(d)<=int(n) and int(count)==int(d)*151936 and float(worst)<1e-4)
        print("0.6B decisions",sum(int(r[2]) for r in rows),"source checked",sum(int(r[2])*int(r[4]) for r in rows))

    big=read("big")
    check("checked 399 tensor spans" in big and "38 segments 16381470720 bytes 331 ops" in big)
    check("submissions=1 waits=1" in big and "PASS Qwen3-8B" in big)
    rows=re.findall(r"^step (\d+) CPU=(\d+) GPU=(\d+) relative=(\S+)",big,re.M)
    check([int(r[0]) for r in rows]==list(range(6))+list(range(4))+[0,1])
    check(all(cpu==gpu and 0<=float(err)<1e-4 for _,cpu,gpu,err in rows))
    check([int(r[1]) for r in rows[-2:]]==[19,151645])
    print("8B decisions",len(rows),"logits",len(rows)*151936,"max error",max(float(r[3]) for r in rows))
    arm=read("arm")
    ids=re.search(r"PASS ARM64 assembly vs source, logits=455808 ids (.*)",arm).group(1)
    check(ids==" ".join(r[1] for r in rows[:3]) and "Metal.framework" not in arm)
    check("aios_dot_4096" in arm and "aios_dot_12288" in arm)
    block=read("block")
    check("1466 headers in 33 shards" in block and "verified block tensors 24" in block)
    runs=re.findall(r"^step=(\d) residual_rel=(\S+) state_rel=(\S+) ids=(.*)",block,re.M)
    check([s[0] for s in runs]==list("0120") and runs[0]==runs[3])
    for _,x,y,route in runs:
        ids=list(map(int,route.split()))
        check(len(set(ids))==len(ids)==8 and min(ids)>=0 and max(ids)<256)
        check(0<=float(x)<1e-4 and 0<=float(y)<1e-4)
    check("PASS Qwen4 original layer 0" in block)
    check("PASS compiled library and device slices" in read("device"))
    print("PASS E76-E81+ correctness records. No performance inference.")


if __name__=="__main__":
    review()
