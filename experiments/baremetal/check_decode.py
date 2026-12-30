"""Compare one-input trajectories and all final logits with a one-row control."""
from pathlib import Path
import os,sys,subprocess
from compare import ABI,metadata,require

def request(token,limit):
    return ABI.pack(1,limit,0xffffffff,0,0,token,*([0]*575))


def check(pkg,control,candidate,token):
    meta=metadata(pkg)
    require(0<=token<meta['vocab'],'token')
    # Inspect four prefixes, full trajectory, second input and replay.
    cases=[(token,n) for n in [1,2,4,16,32]]+[((token+1)%meta['vocab'],3),(token,32)]
    data=b''.join(request(*case) for case in cases)
    stride=ABI.size+4*meta['vocab']
    def run(exe,n):
        proc=subprocess.run([exe,pkg/'data.bin'],input=data,capture_output=True,
                            env=dict(os.environ,AIOS_THREADS=str(n)),timeout=240,check=True)
        require(len(proc.stdout)==stride*len(cases),'response size')
        for j,(_,length) in enumerate(cases):
            require(ABI.unpack_from(proc.stdout,stride*j)[3:5]==(length,0),'header')
        return proc.stdout
    gold=run(control,4)
    require(gold[4*stride:5*stride]==gold[-stride:],'replay')
    for n in (1,2,4):
        require(run(candidate,n)==gold,'full row mismatch')
        print('PASS',candidate,n,'workers, 7 requests including 32 outputs and replay, exact IDs and final rows',flush=True)

if __name__=='__main__':
    check(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
