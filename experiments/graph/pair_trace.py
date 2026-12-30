"""Summarize exported compute intervals for the isolated benchmark process only."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET


def summarize(path,stdout,states_path):
    times=re.findall(r"^([0-9.]+) ([0-9.]+) (?:\d+ ){31}\d+$",Path(stdout).read_text(),re.M)
    if len(times)!=1:raise ValueError("one complete 32-token request required")
    first,total=map(float,times[0])
    tree=ET.parse(path)
    refs={n.get("id"):n for n in tree.iter() if n.get("id")}
    columns=[n.findtext("mnemonic") for n in tree.findall(".//schema/col")]
    active=[]
    states=Counter()
    targets=set()
    for row in tree.findall(".//row"):
        data=dict(zip(columns,[refs[n.get("ref")] if n.get("ref") else n for n in row],strict=True))
        name=data["process"].get("fmt","")
        if not re.fullmatch(r"run \(\d+\)",name):continue
        if data["channel-name"].get("fmt")!="Compute" or data["event-depth"].text!="0":continue
        targets.add(name)
        state=data["state"].get("fmt")
        start=int(data["start"].text)
        dt=int(data["duration"].text)
        states[state]+=dt
        if state=="Active":active.append((start,start+dt))
    if len(targets)!=1 or not active:raise ValueError("target")
    merged=[]
    end=busy=0
    for a,b in sorted(active):
        if b>max(a,end):merged.append((max(a,end),b))
        busy+=max(0,b-max(a,end))
        end=max(b,end)
    pst=ET.parse(states_path)
    refs={n.get("id"):n for n in pst.iter() if n.get("id")}
    labels=[n.findtext("mnemonic") for n in pst.findall(".//schema/col")]
    ms=Counter()
    for row in pst.findall(".//row"):
        values=dict(zip(labels,[int((refs[n.get("ref")] if n.get("ref") else n).text) for n in row],strict=True))
        a=values["start"]
        b=a+values["duration"]
        ms[values["state"]]+=sum(max(0,min(b,y)-max(a,x)) for x,y in merged)/1e6
    if sum(ms.values())>busy/1e6+.001:raise ValueError("overlapping device states")
    log=Path(stdout).read_text()
    mm=set(re.findall(r"loaded (kernel_mul_mm_\S+)",log))
    if len(mm)!=1 or not next(iter(mm)).startswith("kernel_mul_mm_bf16_f32_bci="):
        raise ValueError("unexpected external matrix kernel")
    print("external",next(iter(mm)))
    print("device state overlap ms", {k:round(v,3) for k,v in ms.items()},
          "uncovered ms",round(busy/1e6-sum(ms.values()),3))
    print("first total ms",first,total,"active intervals",len(active),"compute union ms",round(busy/1e6,3),
          "span ms",round((end-min(active)[0])/1e6,3),
          "state ms",{k:round(v/1e6,3) for k,v in states.items()})


def schedule():
    # Cross-check the benchmark-only product classifier on the deployed image.
    root=Path(Path("build/isa/mixed").read_text().strip())
    m=json.loads((root/"manifest.json").read_text())
    binding=(root/"binding.inc").read_text()
    if hashlib.sha256((root/"window").read_bytes()).hexdigest()!=m["binding"]["worker"]:
        raise ValueError("stale worker")
    print("worker",m["binding"]["worker"],"weights",m["weights_sha256"])
    for plan,file in (("step","graph"),("prompt","prefill")):
        raw=(root/(file+".inc")).read_text().split("Call calls[]=")[1].split(";")[0]
        rows=[list(map(int,re.findall(r"\d+",s))) for s in
              re.findall(r"\{\d+,\d+,\d+,\d+,\{[\d,]+\}\}",raw)]
        keys=[p["call"] for p in m["prefill"]["dense"]] if plan=="prompt" else []
        ops=binding.split("Instruction "+plan+"Plan[]=")[1].split(";")[0]
        vectors=[]
        matrices=[]
        for index in re.findall(r"\{CallGraph,(\d+),",ops):
            j=int(index)
            _,n,count,threads,_,w,*_=rows[j]
            if count==2 and w<m["memory"]["constant_bytes"] and threads==n*32 and n>=1024:
                vectors.append(j)
            if j in keys:matrices.append(j)
        if (len(vectors)+len(keys)!=197 or matrices!=sorted(keys) or set(vectors)&set(keys)
                or rows[vectors[-1]][1]!=151936 or ops.count("Attention")!=28):
            raise ValueError("matrix classification")
        print(plan,"full selection",len(matrices),"matrix",len(vectors),"vector including head",28,"attention")
    shader=Path("build/pair/ggml-1.3.0/src/ggml-metal/kernels/mul_mm.metal").read_text()
    default=next(s for s in shader.splitlines() if 'host_name("kernel_mul_mm_bf16_f32")' in s)
    if ("kernel_mul_mm<bfloat, bfloat," not in default or
            " = (S1_2x4)(*((device T1_2x4 *) y))" not in shader or
            "simdgroup_float8x8 mc[" not in shader):
        raise ValueError("ggml precision")
    print("ggml 1.3.0 default matrix stages BF16 operands with float accumulator")
    print("ggml matrix source",hashlib.sha256(shader.encode()).hexdigest())


if __name__=="__main__":
    if sys.argv[1:]==["schedule"]:schedule()
    else:summarize(*sys.argv[1:])
