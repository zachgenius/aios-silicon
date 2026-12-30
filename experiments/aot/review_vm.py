"""Recompute E82-E84 evidence without checkpoints or Metal."""
from ast import literal_eval
from pathlib import Path
import sys

from review import check,read

sys.path.insert(0,str(Path("scripts").resolve()))
from vm_choices import Job,bits


def score_bits(text):
    return bits(float(text))


def rows(text):
    return [line.split(",") for line in text.splitlines() if line.startswith("result,")]


def audit():
    first=read("vm-full")
    paired=read("vm-score")
    release=read("vm-release")
    check("vm submissions=1 waits=1" in first and "ARM64 vs GPU" in first)
    check(paired.count("vm submissions=8 waits=8")==2 and
          paired.count("kernel=score4")==1 and "rows=151936 slots=2" in paired and
          "rows=4 slots=2" in paired)
    results=rows(paired)
    check(len(results)==16 and results[:8]==results[8:])
    check(rows(first)==results[:1] and results[0][2:]==results[7][2:])
    calls=positions=restores=0
    reference=list(map(score_bits,results[0][-8:]))
    for i,(mask,work,cap,allowance) in enumerate([
            (3,5,3,128),(3,5,7,128),(1,2,3,2),(0,0,3,1),
            (2,2,3,2),(3,5,0,128),(0,0,3,0),(3,5,3,128)]):
        record=results[i]
        check(int(record[1])==i and tuple(map(int,record[6:8]))==(mask,work))
        order=(2,0,0,1) if i==5 else range(4)
        job=Job(tuple(order),(4,3,1,1),cap,(),allowance=allowance)
        job.verify(record)
        for j,score in enumerate(record[-8:]):
            slot=j//4
            prompt=1-slot if i in (1,4) else slot
            expected=reference[4*prompt+order[j%4]] if mask&(1<<slot) else 0
            check(score_bits(score)==expected)
        calls+=mask.bit_count()
        positions+=work
        restores+=int(record[5])
    print("8 paired requests per mode, model calls",calls,"positions",positions,
          "active scores",calls*4,"restores",restores)
    check("PASS both score windows against ARM64" in release and "kernel=score4" in release)
    window,=rows(release)
    check(window[2:10]==["1","5","0","0","3","5","1","1"])
    check(list(map(score_bits,window[10:14]))==reference[:4] and len(window)==18)
    check(list(map(score_bits,window[14:]))!=reference[4:])
    check("vm submissions=1 waits=1" in release and release.count("PASS rejected vm:")==3)
    check("PASS bounded CLI" in release and "PASS symbolic-only" in release)
    line=next(line for line in release.splitlines() if line.startswith("choose ") and "'neural'" in line)
    answer=literal_eval(line[line.index("{"):])
    check(answer["model"]=="Qwen3-8B" and answer["scoring"]==["qwen"]*2)
    check(0<answer["forwards"]<=128 and answer["cost"]<=answer["cap"]==5)
    check(answer["answer"]==["lamp","fan"] and answer["forwards"]==19 and answer["restores"]==0)
    print("CLI",answer["answer"],"cost",answer["cost"],"positions",answer["forwards"])
    print("PASS exact score bits across controls, permutations and skipped calls, independent pair enumeration")


if __name__=="__main__":
    audit()
