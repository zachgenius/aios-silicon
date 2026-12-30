"""Compare native direct cache and final-only variants. Only engine time is measured."""
import os
from pathlib import Path
from statistics import median
import subprocess,sys
from compare import ABI,metadata,require


def measure(pkg,control,candidate,edge):
    meta=metadata(pkg)
    original=edge.with_suffix('.req').read_bytes()
    n=ABI.unpack(original)
    require(n[:2]==(449,64),'edge request')
    def request(length,limit):
        ids=n[5:5+length]
        return ABI.pack(length,limit,0xffffffff,0,0,*ids,*([0]*(576-length)))
    def run(exe,data):
        p=subprocess.run([exe,pkg/'data.bin'],input=data,capture_output=True,check=True,
                         timeout=300,env=dict(os.environ,AIOS_THREADS='2'))
        step=ABI.size+4*meta['vocab']
        count=len(data)//ABI.size
        clocks=list(map(int,p.stderr.splitlines()))
        require(len(p.stdout)==count*step and len(clocks)==count,'shape')
        for i in range(count):
            h=ABI.unpack_from(p.stdout,step*i)
            require(h[3:5]==(h[1],0),'status')
        return p.stdout,clocks
    actual,_=run(candidate,original)
    require(actual==edge.with_suffix('.out').read_bytes(),'boundary full row')
    print('PASS',pkg.name,'all 64 tokens and final row at 512 positions',flush=True)
    if meta['vocab']!=151936:
        return
    cases=[(1,1),(32,1),(128,1),(32,8)]
    sample=request(5,2)+b''.join(request(*case) for case in cases)
    gold=None
    times={control:[],candidate:[]}
    for trial in range(4):
        order=[control,candidate] if trial%2==0 else [candidate,control]
        for exe in order:
            result,us=run(exe,sample)
            if gold is None:
                gold=result
            require(result==gold,'control mismatch')
            times[exe].append(us[1:])
    for j,case in enumerate(cases):
        a,b=([x[j] for x in times[exe]] for exe in (control,candidate))
        print('prompt, outputs',case,'us',a,b,'median',median(a),median(b),
              'ratio',round(median(a)/median(b),3),flush=True)

if __name__=='__main__':
    measure(*map(Path,sys.argv[1:]))
