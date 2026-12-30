"""Audit replay dimensions, oracle decisions and RVM results without weights."""
import hashlib
import re
import sys
from pathlib import Path

from review import check,read
from review_vm import rows

sys.path.insert(0,str(Path("scripts").resolve()))
from vm_choices import Job


def generation(name,small):
    text=read(name)
    counts=re.findall(r"compiled gpu=Apple M3 Max archive_hits=10 ops=(\d+) prefix=(\d+)",text)
    if small:
        check(counts==[("259","254"),("261","255")])
        check(text.count("PASS old schedule")==2 and "PASS six standalone files" in text)
        records=re.findall(r"^exact prompt=(\d+) limit=(\d+) decisions=(\d+) logits=(\d+) cpu=(\d) worst_relative=(\S+)",text,re.M)
        check(len(records)==12 and records[:6]==records[6:])
        check(sum(int(r[2]) for r in records[:6])==109)
        check(sum(int(r[2])*int(r[4]) for r in records[:6])==32)
        for p,n,d,count,cpu,err in records:
            check(int(p)+int(n)<=128 and int(d)<=int(n) and int(count)==int(d)*151936 and 0<=float(err)<1e-4)
    else:
        check(counts==[("331","326"),("333","327")])
        check(text.count("PASS Qwen3-8B source shards")==2)
        records=re.findall(r"^step (\d+) CPU=(\d+) GPU=(\d+) relative=(\S+)",text,re.M)
        check(len(records)==24 and records[:12]==records[12:])
        check(all(cpu==gpu and 0<=float(err)<1e-4 for _,cpu,gpu,err in records))
        check([int(r[1]) for r in records[10:12]]==[19,151645])
    if name.startswith("profile-"):
        profile="1024 heads=16 ff=3072" if small else "4096 heads=32 ff=12288"
        check(f"Metal profile width={profile} KV=1024 positions=128 vocab=151936 tile=1024" in text)
        check("rejected 28 invalid variants" in text)
    print("generation",counts,"worst reported CPU relative L2",max(float(r[-1]) for r in records))
    return records


def vm(name):
    text=read(name)
    check("E50 PASS source-free strict replay" in text)
    check(re.findall(r"VM replay prefix=(\d+) score=(\d+)",text)==
          [("326","328"),("327","329"),("327","330")])
    check(text.count("vm submissions=10 waits=10")==3)
    data=rows(text)
    check(len(data)==30 and data[:10]==data[10:20]==data[20:])
    check(data[0][2:]==data[9][2:] and data[:8]==rows(read("vm-score"))[:8])
    calls=work=backs=0
    for i,(mask,positions,cap,budget) in enumerate([
            (3,5,3,128),(3,5,7,128),(1,2,3,2),(0,0,3,1),(2,2,3,2),
            (3,5,0,128),(0,0,3,0),(3,5,3,128),(3,5,7,128),(3,5,3,128)]):
        row=data[i]
        check(int(row[1])==i and tuple(map(int,row[6:8]))==(mask,positions))
        Job((),(4,3,1,1),cap,(),allowance=budget).verify(row)
        calls+=mask.bit_count()
        work+=positions
        backs+=int(row[5])
    check(all(float(x)!=0 for x in data[8][-8:]))
    print("per mode",calls,"model calls",work,"positions",backs,"restores",4*calls,"active scores")
    return data


if __name__=="__main__":
    for size in ("small","big"):
        check(generation("replay-"+size,size=="small")==generation("profile-"+size,size=="small"))
    if sys.argv[1:]==["--headers"]:
        for label,model in (("small","qwen"),("big","8b")):
            trace=read("profile-"+label)
            for suffix in ("","_split"):
                name="schedule"+suffix+".hpp"
                digest=hashlib.sha256((Path("build/aot")/model/name).read_bytes()).hexdigest()
                check(any("split "+str(bool(suffix))+" " in line and line.endswith("schedule "+digest)
                          for line in trace.splitlines()))
                print("matched",model,name,digest)
    check(vm("replay-vm")==vm("profile-vm"))
    print("PASS generation decisions and reported errors unchanged, all VM rows match across profiles")
