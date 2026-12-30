"""Byte checks against the original serial host binary with identical requests."""
from pathlib import Path
import os,subprocess,sys
from compare import metadata,require,ABI

def check(pkg,cases,serial,parallel):
    meta=metadata(pkg)
    require(meta['parallel_rows'],'parallel package')
    inputs=[(cases/f'{i}.req').read_bytes() for i in range(9)]
    inputs+=[inputs[0]]
    def run(exe,n):
        p=subprocess.run([exe,pkg/'data.bin'],input=b''.join(inputs),capture_output=True,
                         env=dict(os.environ,AIOS_THREADS=str(n)),check=True,timeout=360)
        span=ABI.size+4*meta['vocab']
        require(len(p.stdout)==span*len(inputs) and p.stdout[:span]==p.stdout[-span:],'isolation')
        return p.stdout
    gold=run(serial,1)
    for threads in (1,2,3,4):
        require(run(parallel,threads)==gold,('mismatch',threads))
        print('PASS',pkg.name,threads,'workers, 9 fixtures + replay, full response and final rows',flush=True)

if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
