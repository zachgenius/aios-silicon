"""Exercise the same model as target and self-draft. Compare complete rows."""
from pathlib import Path
import os,subprocess,sys
from compare import ABI,metadata,require


def request(ids,limit,eos=0xffffffff):
    return ABI.pack(len(ids),limit,eos,0,0,*ids,*([0]*(576-len(ids))))


def run(pkg,meta,cmd,frames,workers=4):
    p=subprocess.run(cmd,input=b''.join(frames),capture_output=True,check=True,
                     env=dict(os.environ,AIOS_THREADS=str(workers),AIOS_VERIFY_STATS='1'),timeout=360)
    stride=ABI.size+4*meta['vocab']
    require(len(p.stdout)==stride*len(frames),'response size')
    lines=iter(p.stderr.decode().splitlines())
    rows=[]
    for j,frame in enumerate(frames):
        r=ABI.unpack_from(p.stdout,j*stride)
        require(not r[4] and r[3] and (r[3]==r[1] or r[516+r[3]]==r[2]),'generation status')
        us=int(next(lines))
        row=dict(us=us,outputs=r[3])
        if len(cmd)>2:
            tag,*counts=next(lines).split()
            require(tag=='VERIFY' and len(counts)==5,'verification')
            hist=list(map(int,counts[:4]))
            matched=int(counts[4])
            tag,*counters=next(lines).split()
            require(tag=='DRAFT' and len(counters)==4,'draft')
            total,draft,verify,covered=map(int,counters)
            blocks=sum(hist)
            used=sum((i+1)*v for i,v in enumerate(hist))
            require(total>=draft+verify and total and 0<=covered<=blocks and used<r[3],'timers or count')
            if r[2]==0xffffffff:
                require(matched==used-blocks and r[3]-used<=4,'prefix')
            row.update(hist=hist,matched=matched,covered=covered,draft=round(us*draft/total),
                       verify=round(us*verify/total))
        rows.append(row)
    require(list(lines)==[],'extra metrics')
    return p.stdout,rows


def check(pkg,control,candidate,depth):
    meta=metadata(pkg)
    require(meta['draft_screen'] and meta['verify4'],'draft package')
    data=pkg/'data.bin'
    seed=[42,17,67,220,10]
    frames=[request(seed,k) for k in (1,4,5,8,9,12)]+[request([42],9),request(seed,12)]
    reference,_=run(pkg,meta,[control,data],frames)
    stride=ABI.size+4*meta['vocab']
    require(reference[5*stride:6*stride]==reference[-stride:],'isolation')
    for front,back,mode in [(depth,0,1),(1,1,0),(0,depth,0),(depth,0,2)]:
        actual,stats=run(pkg,meta,[candidate,data,str(front),str(back),str(mode)],frames)
        require(actual==reference,'exact output')
        if mode==1:
            for row in stats:
                require(row['hist']==[0,0,0,(row['outputs']-1)//4],'full-depth self agreement')
        print('PASS',pkg.name,front,back,mode,'8 complete responses including replay',flush=True)
    ids=ABI.unpack_from(reference,5*stride)[517:522]
    frames=[request(seed,12,t) for t in dict.fromkeys(ids)]
    ref,_=run(pkg,meta,[control,data],frames)
    for policy in ((1,1,0),(depth,0,1),(depth,0,2)):
        actual,_=run(pkg,meta,[candidate,data,*map(str,policy)],frames)
        require(actual==ref,'EOS')
    print('PASS',pkg.name,'EOS, full, reduced and reused draft',flush=True)


def boundary(pkg,edge,candidate,depth):
    meta=metadata(pkg)
    frame=edge.with_suffix('.req').read_bytes()
    require(ABI.unpack(frame)[:2]==(449,64),'boundary fixture')
    for policy in ((1,1,0),(depth,0,2)):
        actual,_=run(pkg,meta,[candidate,pkg/'data.bin',*map(str,policy)],[frame])
        require(actual==edge.with_suffix('.out').read_bytes(),'boundary response')
    for policy in ((1,1,2),(depth,1,0)):
        p=subprocess.run([candidate,pkg/'data.bin',*map(str,policy)],input=b'',timeout=10)
        require(p.returncode==1,'unsafe configuration')
    print('PASS',pkg.name,'449+64, both paths match complete responses, invalid depth and partial reuse rejected')


if __name__=='__main__':
    if sys.argv[1]=='--boundary':
        boundary(*map(Path,sys.argv[2:5]),int(sys.argv[5]))
    else:
        check(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
