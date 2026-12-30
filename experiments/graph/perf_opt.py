"""Compare a new compiler mode to the same-residency E91 control."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from statistics import median
import numpy as np
import perf
from compiler import export
from ir import check


def compile_step(mode):
    root=Path(tempfile.mkdtemp(prefix=mode+"-",dir="build/capture/perf"))/"image"
    export(Path("models/qwen3"),dict(input_ids=np.array([[785]],dtype="int64")),
           "auto",root,context=16,opt=mode)
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                    "-framework","Metal","-framework","Foundation","-DAIOS_BENCHMARK",
                    "-iquote",root,"experiments/graph/run.mm","-o",root/"timed"],check=True)
    print("image",mode,root)
    return root


def logits(path):
    data=b"".join(struct.pack("<IIq",0,int(i==0),token) for prompt in perf.prompts
                  for i,token in enumerate(prompt+[-1]*11))
    out=subprocess.run([path/"run","gpu"],input=data,capture_output=True,check=True)
    return np.frombuffer(out.stdout,dtype="<f4").reshape(2,16,-1)


def compare(paths):
    ref=logits(paths["plain"])
    for key,path in paths.items():
        if key=="plain":
            continue
        got=logits(path)
        rel=np.linalg.norm(got-ref,axis=-1)/np.linalg.norm(ref,axis=-1)
        print(key,"32 score rows, max relative L2",float(rel.max()))
        check(rel.max()<1e-4 and np.array_equal(got.argmax(-1),ref.argmax(-1)),"step mismatch")
    times={name:[] for name in paths}
    for r in range(2):
        order=[r,r,1-r,r]
        for name in list(paths)[::1-2*r]:
            perf.idle_required()
            perf.IMAGE=paths[name]
            for i,row in enumerate(perf.generic("gpu",order)):
                check(row["ids"]==ref[order[i],4:].argmax(-1).tolist(),"benchmark IDs")
                if i:
                    times[name].append(row)
                    print("measurement",name,r,i,json.dumps(row))
    for name,rows in times.items():
        print("median",name,"first_ms",round(median(x["first"] for x in rows),3),
              "request_ms",round(median(x["total"] for x in rows),3),
              "decode_tps",round(median(11000/(x["total"]-x["first"]) for x in rows),3))
    perf.idle_required()
    print("PASS paired Metal logits and greedy outputs")


if __name__=="__main__":
    perf.idle_required()
    mode=sys.argv[1]
    paths={"plain":perf.IMAGE}
    for key in sys.argv[2:]:
        paths[key]=Path((perf.ROOT/(key+".path")).read_text().strip())
    paths[mode]=compile_step(mode)
    compare(paths)
    (perf.ROOT/(mode+".path")).write_text(str(paths[mode])+"\n")
