"""Relink a checked window image and prove single-command execution against it."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from binding import link_host
from long_verify import check,digest,execute,generation,prompt,record
from recall_window import cases


def verify(base,dest):
    old=base/"verified"
    report=json.loads((old/"acceptance.json").read_text())
    check(all(digest(old/k)==v for k,v in report["files"].items()),"deployment drift")
    meta=json.loads((old/"manifest.json").read_text())
    b=meta["binding"]
    vocab=meta["outputs"][0]["bytes"]//4
    check(not dest.exists() and not dest.is_symlink(),"destination exists")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root=Path(tmp)
        for path in old.iterdir():
            if path.suffix in (".archive",".metallib") or path.name=="data.bin":
                os.link(path,root/path.name)
        for file in ("graph.inc","prefill.inc","short.inc"):
            os.link(base/"compiler"/file,root/file)
        b["worker"]=link_host(root,b,meta,**b["launch"])
        print("single worker",b["worker"],"base",report["files"]["window"])
        tests=[(4096,32),(1,1),(31,3),(32,1),(256,2),(513,4),(1025,5),(4096,32)]
        jobs=[record(prompt(n) if n>1 else [1],k) for n,k in tests]
        wire=b"".join(jobs)
        rows=np.frombuffer(execute(old,"scores",wire),"<f4").reshape(-1,vocab)
        lines=execute(root,"single",wire).splitlines()
        i=0
        for (n,k),line in zip(tests,lines,strict=True):
            expected=rows[i:i+k].argmax(1).tolist()
            check(generation(line,n,expected)==1,"submissions")
            if n==4096:check(expected==report["verified"]["ids"],"verification fixture")
            i+=k
        check(i==len(rows),"score lengths")
        for (n,k),job,last in [(tests[0],jobs[0],rows[31]),(tests[1],jobs[1],rows[32]),
                                (tests[3],jobs[3],rows[36]),(tests[5],jobs[5],rows[42])]:
            audit=execute(root,"single-audit",job)
            check(audit[:4*vocab]==last.tobytes(),"terminal scores")
            check(audit[4*vocab:]==execute(old,"state",job),"KV mismatch")
            print("exact final scores and cache",n,k,len(audit)-4*vocab)
        stops=report["verified"]["ids"]
        for eos in sorted({stops[0],stops[3],stops[-1]}):
            payload=jobs[0][:8]+struct.pack("<I",eos)+jobs[0][8:]
            line=execute(root,"single-eos",payload)
            check(generation(line,4096,stops[:stops.index(eos)+1])==1,"stop submission")
        for bad in (record([1]*4097,1),record([vocab],1),record([1],65),jobs[0][:-1]):
            p=subprocess.run([root/"window","single"],input=bad,capture_output=True,timeout=30)
            check(p.returncode==1 and not p.stdout,"accepted invalid request")
        tokenizer,facts=cases()
        seq=b"".join(record(tokens,10) for _,_,tokens in facts)
        for (n,code,_),line in zip(facts,execute(root,"single",seq).splitlines(),strict=True):
            fields=line.split()
            check(list(map(int,fields[:3]))==[n,10,1],"recall header")
            answer=tokenizer.decode(list(map(int,fields[7:13]))).strip()
            print("recall",n,code,repr(answer))
            check(answer==code,"recall mismatch")
        b["single"]=4096
        (root/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
        for path in root.glob("*.inc"):
            path.unlink()
        report.update(files={p.name:digest(p) for p in root.iterdir()},
                      single=dict(cases=tests,recall=len(facts),reference=report["files"]["window"]))
        (root/"acceptance.json").write_text(json.dumps(report,indent=2)+"\n")
        root.rename(dest)
    print("PASS single command buffer, exact cache and scores, bounds, stops, isolation and recall",dest)


if __name__=="__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
