"""Replay a trusted short-cache image with only the Python standard library."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys


def replay(root,*,verified=False):
    root=root.resolve()
    sample=(root/"sample.bin").read_bytes()
    report=json.loads((root/"verification.json").read_text())
    manifest=json.loads((root/"manifest.json").read_text())
    records=report["records"]
    if (not 1<=records<=64 or len(sample)!=records*16
            or hashlib.sha256(sample).hexdigest()!=report["request_sha256"]):
        raise ValueError("sample digest or size")
    print("sample",report["request_sha256"],"records",records)
    binary=root/"run"
    print("binary",hashlib.sha256(binary.read_bytes()).hexdigest())
    linked=subprocess.check_output(["otool","-L",binary],text=True).strip()
    print(linked)
    if verified:
        libs=[Path(s.strip().split(" (")[0]).name for s in linked.splitlines()[1:]]
        allowed={"Metal","Foundation","CoreFoundation","libobjc.A.dylib","libc++.1.dylib","libSystem.B.dylib"}
        if not libs or libs!=report["libraries"] or not set(libs)<=allowed:
            raise ValueError("unexpected direct dependencies")
        if (report["cache_contract"]!="incremental" or not report["fill_context"]
                or len(report["continuations"])!=2 or records!=4*report["context"] or (root/"audit").exists()):
            raise ValueError("expected complete incremental verification")
        requests=list(struct.iter_unpack("<IIq",sample))
    width=manifest["outputs"][0]["bytes"]
    for device in ("cpu","gpu"):
        p=subprocess.run([binary,device],input=sample,capture_output=True,cwd="/",timeout=300,check=True)
        if len(p.stdout)!=records*width:
            raise ValueError("unexpected score size")
        print(device,p.stderr.decode().strip(),"bytes",len(p.stdout),"sha256",hashlib.sha256(p.stdout).hexdigest())
        if verified:
            if hashlib.sha256(p.stdout).hexdigest()!=report["score_sha256"][device]:
                raise ValueError("standalone scores differ from the verified run")
            # Read both rounds, including the swapped replay, without a tokenizer.
            for case,expected in enumerate(report["continuations"]):
                for swap in (0,1):
                    start=swap*(records//2)+(case^swap)
                    indices=list(range(start,start+records//2,2))
                    prompt=sum(requests[i][2]!=-1 for i in indices)
                    if not 0<prompt<len(indices):
                        raise ValueError("expected prompt and feedback")
                    ids=[]
                    for i in indices[prompt-1:]:
                        scores=memoryview(p.stdout)[i*width:(i+1)*width].cast("f")
                        ids.append(max(range(len(scores)),key=scores.__getitem__))
                    if ids!=expected:
                        raise ValueError("continuation differs from source")
                print(device,"case",case,"greedy IDs",ids,"both streams")
        if device=="cpu":
            original=p.stdout
        elif original!=p.stdout and not verified:
            raise ValueError("different score bytes")
    if verified:
        print("PASS standalone verified scores and decisions, identical across devices",original==p.stdout)
    else:
        print("PASS standalone score bytes identical across both devices")


if __name__=="__main__":
    replay(Path(sys.argv[1]),verified=sys.argv[2:]==["--verified"])
