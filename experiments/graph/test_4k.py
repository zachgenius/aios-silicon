"""Compare full rows at 4K, across the short softmax limit and with partial tiles."""
from pathlib import Path
import hashlib
import sys
import numpy as np
from test_window import ROOT,prompt,record,invoke,check
from perf_window import idle_required

def main(image):
    lengths=[4352,4095,4096,4097,128,4095]
    payload=b"".join(record(prompt(n),12) for n in lengths)
    print("records",lengths,hashlib.sha256(payload).hexdigest())
    refs=None
    for path in (ROOT,image):
        idle_required()
        print("binary",path,hashlib.sha256((path/"window").read_bytes()).hexdigest())
        rows=np.frombuffer(invoke(path,"scores",payload),"<f4").reshape(len(lengths),12,-1)
        check(np.isfinite(rows).all() and np.array_equal(rows[1],rows[-1]),"stale prefix")
        if refs is None:
            refs=rows
        else:
            for n,x,y in zip(lengths,refs,rows,strict=True):
                err=max(np.linalg.norm(x-y,axis=1)/np.linalg.norm(x,axis=1))
                print(n,"relative L2",float(err),"IDs",y.argmax(1).tolist())
                check(err<1e-4 and np.array_equal(x.argmax(1),y.argmax(1)),"4K row drift")
        lines=invoke(path,"generate",payload).splitlines()
        for n,line,r in zip(lengths,lines,rows,strict=True):
            x=line.split()
            print(path,n,"submits",int(x[2]),"first",float(x[3]),"request",float(x[4]))
            check([int(v) for v in x[7:]]==r.argmax(1).tolist(),"replay drift")
    print("PASS 72 full vocabulary rows, reset and replay vs E108")

if __name__=="__main__":
    main(Path(sys.argv[1]))
