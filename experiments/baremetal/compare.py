"""Compare binary responses with original FP32-model prompts, including the full final row."""
from pathlib import Path
import hashlib, json, math, struct, subprocess, sys

ABI=struct.Struct('<581I')
LONG_ABI=struct.Struct('<2117I')
XL_ABI=struct.Struct('<8261I')


def request_abi(meta):
    capacity=meta['capacity']
    require(type(capacity) is int and 2<=capacity<=8192, 'request capacity')
    if capacity>2048:
        return XL_ABI
    return LONG_ABI if capacity>512 else ABI


def require(ok,reason):
    if not ok:
        raise ValueError(reason)

def metadata(pkg):
    meta=json.loads((pkg/'guest.json').read_text())
    require(meta['version'] in (1,2),'package version')
    if meta['version']==2:
        require(hashlib.sha256((pkg/'layout.h').read_bytes()).hexdigest()==meta['files']['layout.h'],'layout')
    for filename,sha in [('data.bin',meta['files']['data.bin']),('program.inc',meta['program'])]:
        with (pkg/filename).open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==sha,filename)
    return meta

def check(pkg,cases,host):
    meta=metadata(pkg)
    files=sorted(cases.glob('*.req'))
    require(len(files)==9,'fixtures')
    req=[f.read_bytes() for f in files]
    first=ABI.unpack(req[0])
    eos=struct.unpack_from('<I',files[0].with_suffix('.ref').read_bytes())[0]
    def change(index,value):
        copy=list(first)
        copy[index]=value
        return ABI.pack(*copy)
    payload=req+[change(2,eos),change(0,0),change(1,65),change(5,meta['vocab']),change(0,512),req[0]]
    p=subprocess.run([host,pkg/'data.bin'],input=b''.join(payload),capture_output=True,check=True,timeout=420)
    cursor=total=0
    peak=rms=0
    for i,request in enumerate(payload):
        h=ABI.unpack_from(p.stdout,cursor)
        cursor+=ABI.size
        count,status=h[3:5]
        if len(req)<i<len(payload)-1:
            require(status==[1,1,2,1][i-len(req)-1] and not count,'invalid request')
            continue
        row=p.stdout[cursor:cursor+meta['vocab']*4]
        cursor+=len(row)
        require(status==0 and len(row)==meta['vocab']*4 and 1<=count<=64,'status or size')
        ids=list(h[517:517+count])
        if i==len(req):
            require(ids==[eos],'EOS')
            continue
        if i==len(payload)-1:
            require((ids,row)==repeat,'request isolation')
            continue
        if not i:
            repeat=ids,row
        require(count==ABI.unpack(request)[1],'length')
        gold=files[i].with_suffix('.ref').read_bytes()
        expected=list(struct.unpack_from(f'<{count}I',gold))
        require(ids==expected,(host,i,ids,expected))
        scores=memoryview(row).cast('f')
        ref=memoryview(gold)[count*4:].cast('f')
        require(len(scores)==len(ref) and max(range(len(scores)),key=scores.__getitem__)==ids[-1],'final score')
        diffs=[abs(x-y) for x,y in zip(scores,ref)]
        require(all(map(math.isfinite,diffs)),'finite')
        peak=max(peak,max(diffs))
        rms=max(rms,math.sqrt(sum(x*x for x in diffs)/len(diffs)))
        total+=count
    require(cursor==len(p.stdout) and peak<.05 and rms<.01,(cursor,peak,rms))
    print('PASS',host,'tokens',total,'max',peak,'rms',rms,'EOS bounds isolation',flush=True)

if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
