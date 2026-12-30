"""E176. Use frozen E171 executable with matched pairs of prebuilt archives."""
import re
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from attention_verify import IMAGE,settings,record,prompt,check,digest,Tokenizer,SOURCE,calls
from precision_build import folder,schedule,TYPES

ROOT=folder("precision")


def link(base,name):
    # Only enable these images for schedules entirely covered by squareFragments.
    check(schedule(IMAGE)==schedule(ROOT),"square coverage")
    dest=base/name
    dest.mkdir()
    for p in IMAGE.iterdir():
        if p.name in ("data.bin","manifest.json","window") or p.suffix in (".archive",".metallib"):
            src=p
            for stock,kind in (("squareFragments","Product"),("activationFragments","Pack")):
                if p.stem==stock:
                    src=ROOT/(name+kind+p.suffix)
                    if p.suffix==".archive":print(name,stock,digest(src.read_bytes()))
            (dest/p.name).hardlink_to(src)
    return dest


def cases():
    tokenizer=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    fresh=tokenizer.encode("A gardener plants twelve rows of beans and seven rows of carrots. "
        "Each row has nine plants. Three beans fail to sprout and all the carrots grow. "
        "How many plants are growing in total?").ids
    check(32<=len(fresh)<256,"fresh")
    noise=np.random.default_rng(176).integers(2,120000,769).tolist()
    return [prompt(4096),fresh,prompt(5),prompt(31),prompt(32),prompt(255),prompt(256),
            prompt(257),prompt(288),prompt(513),noise,prompt(1024),fresh]


def scores(path,tests,k):
    data=b"".join(record(x,k) for x in tests)
    p=subprocess.run([path/"window","scores"],env=settings(512),input=data,capture_output=True,timeout=180)
    msg=p.stderr.decode()
    check(p.returncode==0 and "policy=native" in msg and "online slice=512 " in msg,msg[-500:])
    check(list(map(int,re.findall(r"online calls=(\d+)",msg)))==[calls(len(x)) for x in tests],"coverage")
    y=np.frombuffer(p.stdout,"<f4").reshape(len(tests),k,151936)
    check(np.isfinite(y).all(),"finite")
    if len(tests)>1:check(y[1].tobytes()==y[-1].tobytes(),"isolation")
    print("request",digest(data),"scores",digest(p.stdout))
    return y


def compare(name,y,ref):
    check(y[2:4].tobytes()==ref[2:4].tobytes(),"short path")
    errors=[]
    drift=[]
    for i,(rows,truth) in enumerate(zip(y,ref,strict=True)):
        for j,(a,b) in enumerate(zip(rows,truth,strict=True)):
            target=b.astype("f8")
            errors.append(float(np.linalg.norm(a-target)/max(np.linalg.norm(target),1e-10)))
            if a.argmax()!=b.argmax():
                drift.append((i,j))
                break  # histories cease to match after this row
    worst=max(errors)
    ok=not drift and worst<1e-4
    print(name,"aligned",len(errors),"first mismatches",drift,"median",float(np.median(errors)),
          "max",worst,"above_limit",sum(x>=1e-4 for x in errors),"ACCEPT" if ok else "REJECT")
    return ok


def main():
    tests=cases()
    print("lengths",list(map(len,tests)),"host",digest((IMAGE/"window").read_bytes()))
    ref=scores(IMAGE,tests,4)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for name in TYPES:
            y=scores(link(Path(tmp),name),tests,4)
            ok=compare(name,y,ref)
            if name in ("fp32","copy"):check(ok and y.tobytes()==ref.tobytes(),"identical control")
    print("PASS controls, request reuse and precision classification")


if __name__=="__main__":
    main()
