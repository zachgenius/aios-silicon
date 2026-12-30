"""Compare one-row and two-row projection schedules on synthetic BF16-rounded weights."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from emit import build
from ir import Graph,check
from source_order import single_row


def cancellation():
    # In FP32, a unit addend between the two large terms disappears. Moving
    # it across columns reveals which partial sums meet before cancellation.
    x=torch.ones(1,1,1024)
    for j in (1,2,4,8,16,32,48,64,128,192,256,512,960):
        w=torch.eye(1024)
        w[:,0]=2.**30
        w[:,j]=-2.**30
        y=torch.nn.functional.linear(x,w)
        indices=torch.where(y.flatten()==0)[0]
        print("pair",0,j,"absorbed",len(indices),"first columns",indices[:10].tolist())


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(428)
    print("torch",torch.__version__)
    cancellation()
    g=Graph(checked_math=True)
    payload=[]
    refs=[]
    for j,(m,k) in enumerate([(1024,1024),(576,576),(192,576),(1024,3072),(576,1536),(1024,2048)]):
        x=torch.randn(1,1,k)
        w=torch.randn(m,k).bfloat16().float()
        one=torch.nn.functional.linear(x,w)
        two=torch.nn.functional.linear(x.repeat(1,2,1),w)[:,:1]
        refs.append((one.numpy(),two.numpy()))
        payload.append(x.numpy().tobytes())
        a=g.input(str(j),x.shape,"float32")
        b=g.constant(w.numpy())
        g.outputs[str(j)]=g.matmul(a,b,linear=True)
        print("shape",m,k,"source agreement",int((one==two).sum()),"/",m)
    check(single_row(g)==len(refs),"missing projections")
    # The same inputs and weights also run through the original serial path.
    for j in range(len(refs)):
        _,args,_,_=g.calls[j]
        g.outputs["serial"+str(j)]=g.matmul(*args,linear=True)
    with TemporaryDirectory(dir="build/capture") as tmp:
        root=Path(tmp)/"image"
        build(g,root,archive=True)
        for device in ("cpu","gpu"):
            p=subprocess.run([root/"run",device],input=b"".join(payload),capture_output=True,check=True)
            print(device,p.stderr.decode().strip())
            actual=np.frombuffer(p.stdout,dtype="<f4").reshape(2,-1)
            for i in (0,1):
                ref=np.concatenate([r[i].ravel() for r in refs])
                print("schedule",("one","serial")[i],"values",len(ref),
                      "mismatches",int((actual[i]!=ref).sum()),"max",float(np.abs(actual[i]-ref).max()))
                check(actual[i].tobytes()==ref.tobytes(),"projection fingerprint changed")


if __name__=="__main__":
    main()
