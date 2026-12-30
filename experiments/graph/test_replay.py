"""Rebuild the host on the linked images and compare control and replay."""
import hashlib
import json
from pathlib import Path
import subprocess
from test_batch import request,run,ROOT,idle_required
from test_graph import examples
from ir import check


def replies(image,mode,payload):
    lines=run(image,mode,payload).splitlines()
    result=[]
    for line in lines:
        n,stop,submits,first,total,gpu,*ids=line.split()
        check(0<float(gpu)<=float(total)*1.05 and 0<float(first)<=float(total),"timing")
        check(len(ids)==int(n) and (mode!="replay" or int(submits)==1 and first==total),"count")
        result.append((int(stop),list(map(int,ids))))
    return result


def verify(name):
    idle_required()
    image=Path((ROOT/(name+".linked")).read_text().strip())
    print("deployment",image)
    subprocess.run(["xcrun","clang++","-std=c++20","-ffp-contract=off","-O2","-fobjc-arc",
                    "-framework","Metal","-framework","Foundation","-iquote",image,
                    "experiments/graph/run.mm","-o",image/"run"],check=True)
    for f in ("run","graph.inc","prefill.inc"):
        print(f,hashlib.sha256((image/f).read_bytes()).hexdigest())
    meta=json.loads((image/"manifest.json").read_text())
    print("weights",meta["weights_sha256"])
    check_requests(name,image)
    idle_required()


def check_requests(name,image):
    a,b=[case["input_ids"][0].tolist() for case in examples(name)]
    cases=[a,b,a[:1],b[:4],a+[13,17],(b*4)[:16],a]
    limits=[17-len(p) for p in cases]
    raw=b"".join(request(p,n,i%2) for i,(p,n) in enumerate(zip(cases,limits)))
    ref=replies(image,"batch",raw)
    got=replies(image,"replay",raw)
    check(len(ref)==len(cases) and got==ref and got[0]==got[-1],"replay parity")
    for p,n,(stop,ids) in zip(cases,limits,got):
        check(stop==0 and n==len(ids),"length")
        print("length",len(p),n,ids)
    tests=[]
    expect=[]
    for i,(p,n,(_,ids)) in enumerate(zip(cases,limits,ref)):
        for j in [0,len(ids)//2,len(ids)-1]:
            eos=ids[j]
            tests.append(request(p,n,(i+j)%2,eos))
            expect.append((1,ids[:ids.index(eos)+1]))
        tests.append(request(p,n,i%2))
        expect.append((0,ids))
    for mode in ("batch","replay"):
        check(replies(image,mode,b"".join(tests))==expect,"EOS or reset mismatch "+mode)
    print("PASS",name,"exact context, immediate and later stops, repeated requests",len(tests))
    if name=="quantized":
        for data,why in [(request([],1),"bounds"),(request(a,13),"bounds"),
                         (request(a,0),"bounds"),(request(b,1,2),"bounds"),
                         (request(a,1,eos=32000),"bounds"),(request([32000],1),"range"),
                         (request(b,1)[:-1],"incomplete prompt"),(b"x","incomplete request"),
                         (request(b,1)*65,"request limit")]:
            p=subprocess.run([image/"run","replay"],input=data,capture_output=True,timeout=120)
            check(p.returncode==1 and why.encode() in p.stderr and
                  len(p.stdout.splitlines())==(64 if why=="request limit" else 0),why)
        print("PASS nine invalid requests and limits")


if __name__=="__main__":
    for name in ("quantized","decoder"):
        verify(name)
