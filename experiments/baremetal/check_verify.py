"""Differential checks against E568 before timing. No future IDs in proposals."""
import os,sys,subprocess
from pathlib import Path
from compare import ABI,metadata,require
from verify_cases import PROMPTS,read,replay


def frame(ids,limit,eos=0xffffffff):
    return ABI.pack(len(ids),limit,eos,0,0,*ids,*([0]*(576-len(ids))))


def check(pkg,control,candidate,fixtures,edge):
    meta=metadata(pkg)
    require(meta.get('verify4') and meta['prompt_tile']==4,'verifier')
    stride=ABI.size+4*meta['vocab']
    def run(exe,cases,n=4):
        proc=subprocess.run([exe,pkg/'data.bin'],input=b''.join(cases),capture_output=True,
                            timeout=360,env=dict(os.environ,AIOS_THREADS=str(n),AIOS_VERIFY_STATS='1'),check=True)
        require(len(proc.stdout)==len(cases)*stride,'response size')
        lines=proc.stderr.decode().splitlines()
        reports=[tuple(map(int,s.split()[1:])) for s in lines if s.startswith('VERIFY ')]
        require(len(reports)==(len(cases) if exe==candidate else 0),'reports')
        return [proc.stdout[i:i+stride] for i in range(0,len(proc.stdout),stride)],reports

    def compare(cases,workers=(4,),timed=False):
        gold,_=run(control,cases)
        for n in workers:
            rows,stats=run(candidate,cases,n)
            for i,(a,b) in enumerate(zip(gold,rows,strict=True)):
                require(a==b,('full response mismatch',i,n))
                r=ABI.unpack_from(b)
                ids=r[517:517+r[3]]
                require(not r[4] and ids and (len(ids)==r[1] or ids[-1]==r[2]),'status')
                if meta.get('defer_head'):
                    h=stats[i]
                    used=sum((j+1)*v for j,v in enumerate(h[:4]))
                    require(len(h)==5 and min(h)>=0 and 0<=used<len(ids),'commit histogram')
                    if r[2]==0xffffffff:
                        require(h[4]==used-sum(h[:4]) and len(ids)-used<=4,'matches or tail')
                elif r[2]==0xffffffff:
                    require(stats[i]==replay(r[5:5+r[0]],ids),('history replay',i))
                if timed:
                    print(PROMPTS[i][0],stats[i],flush=True)
            print('PASS',pkg.name,n,'workers',len(cases),'exact responses and all final logits',flush=True)
        return gold,stats

    # Strongly periodic inputs make verified tokens likely on all three models.
    # A one-token disruption tests stale cache reuse after a wrong prediction.
    pattern=(15,25,220,17,19,22)
    seed=pattern*5
    cases=[frame(seed,k) for k in (1,4,5,6,8,9,13)]
    cases+=[frame(seed+(15,25,220,31,19,22),16),frame((11,)*9,13),frame(seed,13)]
    gold,stats=compare(cases,(1,4))
    require(gold[6]==gold[-1] and stats[6]==stats[-1],'request isolation')
    # Use targets only to select EOS test IDs, never to feed the verifier.
    ids=ABI.unpack_from(gold[6])[517:523]
    eos_cases=[frame(seed,13,eos) for eos in dict.fromkeys(ids)]
    stopped,events=compare(eos_cases)
    for answer,eos in zip(stopped,dict.fromkeys(ids),strict=True):
        require(ABI.unpack_from(answer)[3]==ids.index(eos)+1,'EOS location')
    print('EOS block histogram and matches',events,flush=True)
    original=edge.with_suffix('.req').read_bytes()
    rows,stats=run(candidate,[original])
    require(rows[0]==edge.with_suffix('.out').read_bytes(),'512-position boundary')
    print('PASS',pkg.name,'449+64 boundary',stats[0],flush=True)
    if meta['vocab']==151936:
        if meta.get('defer_head'):
            from screen_draft import load
            _,cases=load(fixtures,final=True)
            _,stats=compare(cases)
            print('Frozen cases',stats,flush=True)
        else:
            compare([frame(ids,k) for ids,k in read(fixtures)[1:1+len(PROMPTS)]],timed=True)


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
