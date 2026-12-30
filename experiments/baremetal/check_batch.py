"""Check four independent streams against identical sequential requests."""
from pathlib import Path
import os,sys,subprocess,struct
from compare import ABI,metadata,require
from check_decode import request


def check(pkg,cases,control,candidate):
    meta=metadata(pkg)
    require(meta.get('batch_size')==4,'batch build')
    samples=[(cases/f'{i}.req').read_bytes() for i in range(9)]
    eos=struct.unpack_from('<I',(cases/'1.ref').read_bytes())[0]
    early=bytearray(samples[1])
    struct.pack_into('<I',early,8,eos)
    bad=request(meta['vocab'],1)
    # End lanes at different times, including the middle of a live range.
    frames=samples+[early,bad,samples[0]]+samples[:4]
    lengths=32 if meta['vocab']==151936 else 8
    frames.extend(request(i,lengths) for i in [6471,220,15,25])
    def run(exe,n):
        p=subprocess.run([exe,pkg/'data.bin'],input=b''.join(frames),capture_output=True,
                         timeout=360,env=dict(os.environ,AIOS_THREADS=str(n)),check=True)
        rows=[]
        off=0
        for i in range(len(frames)):
            r=ABI.unpack_from(p.stdout,off)
            require(r[4]==(2 if i==10 else 0),'status')
            if i==9:
                require(r[3]==1 and r[517]==eos,'EOS')
            end=off+ABI.size+(0 if r[4] else 4*meta['vocab'])
            rows.append(p.stdout[off:end])
            off=end
        require(len(p.stdout)==off and rows[:4]==rows[12:16] and rows[11]==rows[0],'isolation')
        return rows
    gold=run(control,4)
    for n in (1,4):
        rows=run(candidate,n)
        for i,(a,b) in enumerate(zip(gold,rows,strict=True)):
            require(a==b,('full response mismatch',i))
        print('PASS',pkg.name,n,'workers, 20 frames, mixed lengths, EOS, rejection, replay and final rows',flush=True)

def boundary(pkg,edge,candidate):
    meta=metadata(pkg)
    original=edge.with_suffix('.req').read_bytes()
    expected=edge.with_suffix('.out').read_bytes()
    require(ABI.unpack(original)[:2]==(449,64) and len(expected)==ABI.size+4*meta['vocab'],'edge case')
    p=subprocess.run([candidate,pkg/'data.bin'],input=original*4,capture_output=True,check=True,
                     timeout=360,env=dict(os.environ,AIOS_THREADS='4'))
    require(p.stdout==expected*4,'boundary mismatch')
    print('PASS',pkg.name,'four simultaneous 512-position streams, all 64 IDs and full final rows')


if __name__=='__main__':
    if sys.argv[1]=='--boundary':
        boundary(*map(Path,sys.argv[2:]))
    else:
        check(*map(Path,sys.argv[1:]))
