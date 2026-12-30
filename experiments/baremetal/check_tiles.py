"""Screen prompt tiles on a native x86 host before the firmware comparison."""
import os
from pathlib import Path
from statistics import median
import subprocess,sys
from compare import ABI,metadata,require


def sweep(pkg,edge,programs):
    meta=metadata(pkg)
    n=ABI.unpack(edge.with_suffix('.req').read_bytes())
    require(n[:2]==(449,64),'edge request')
    def request(length):
        return ABI.pack(length,1,0xffffffff,0,0,*n[5:5+length],*([0]*(576-length)))
    def run(exe,lengths):
        p=subprocess.run([exe,pkg/'data.bin'],input=b''.join(map(request,lengths)),
                         capture_output=True,check=True,timeout=300,env=dict(os.environ,AIOS_THREADS='2'))
        stride=ABI.size+4*meta['vocab']
        clocks=list(map(int,p.stderr.splitlines()))
        require(len(p.stdout)==len(lengths)*stride and len(clocks)==len(lengths),'shape')
        for i in range(len(lengths)):
            require(ABI.unpack_from(p.stdout,stride*i)[3:5]==(1,0),'status')
        return p.stdout,clocks
    # Vary the final lane, cover block boundaries and replay a prior request.
    lengths=[2,3,4,5,7,8,9,15,16,17,2]
    gold=run(programs[0],lengths)[0]
    for exe in programs[1:]:
        require(run(exe,lengths)[0]==gold,'tile tail mismatch')
        print('PASS',exe,'prompt lengths',lengths,'all rows',flush=True)
    times={exe:[] for exe in programs}
    lengths=[5,32,128]
    gold=None
    for i in range(len(programs)):
        for exe in programs[i:]+programs[:i]:
            data,us=run(exe,lengths)
            if gold is None:
                gold=data
            require(data==gold,'timing output mismatch')
            times[exe].append(us[1:])
    for exe,samples in times.items():
        print(exe,'32 and 128 input, one output, us',samples,'medians',list(map(median,zip(*samples))))

if __name__=='__main__':
    sweep(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
