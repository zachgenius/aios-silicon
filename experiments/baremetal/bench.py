"""Paired single-thread Linux engine times. Keep emulation out of this comparison."""
from compare import ABI, require
import statistics,struct,subprocess,sys
from pathlib import Path

def bench(pkg,root,fixture):
    request=fixture.read_bytes()
    h=ABI.unpack(request)
    require(h[0]==2 and h[1]==4,'two prompt tokens, four outputs')
    times={'sse2':[],'avx2':[]}
    for trial in range(4):
        for arch in (list(times) if trial%2==0 else list(reversed(times))):
            p=subprocess.run([root/arch/'host',pkg/'data.bin'],input=request*4,capture_output=True,check=True)
            stride=len(p.stdout)//4
            require(stride>ABI.size and p.stdout==p.stdout[:stride]*4,'repeat')
            row=ABI.unpack_from(p.stdout)
            require(row[3:5]==(4,0) and list(row[517:521])==list(struct.unpack_from('<4I',fixture.with_suffix('.ref').read_bytes())),'fixture')
            samples=[int(x) for x in p.stderr.splitlines()]
            require(len(samples)==4,'timings')
            times[arch].extend(samples[1:])
    for arch,x in times.items():
        print(pkg.name,arch,'us per request',x,'median',statistics.median(x),flush=True)

if __name__=='__main__':
    bench(*map(Path,sys.argv[1:]))
