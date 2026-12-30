"""Select on four prompts, then compare on eight untouched prompts."""
import hashlib,json,sys
from pathlib import Path
from check_draft import run,request
from compare import metadata,require
from draft_cases import SCREEN,HELD,REUSE,FINAL

POLICIES=['1+1','2+2','4+4','8+4','14+6','28+0']
DIGEST='0fa6c9e11bd902e2dbcd493b79f593a535cd046d609cd6401c04b433bb5491cd'


def load(path,reuse=False,final=False):
    expected='d0987f784722bccd4b7785999034a0c33d532a36d2a116c1a82f3e9ebf9ed0a6' if reuse else DIGEST
    if final:
        expected='97a7ae3e1f368a98ea29b87d025f25b288404a92da0127128a5856342e8686ca'
    require(hashlib.sha256(path.read_bytes()).hexdigest()==expected,'frozen e572 cases')
    frames=[]
    for line in path.read_text().splitlines():
        n,limit,eos,*ids=map(int,line.split())
        require(n==len(ids) and eos==0xffffffff and limit+n<=512,'fixture')
        frames.append(request(ids,limit))
    if final:
        require(len(frames)==len(FINAL),'final cases')
        return [],frames
    if reuse:
        require(len(frames)==len(REUSE),'reuse cases')
        return [],frames
    require(len(frames)==len(SCREEN)+len(HELD),'cases')
    return frames[:len(SCREEN)],frames[len(SCREEN):]


def phase(pkg,control,candidate,fixture,output,stage):
    screen,held=load(fixture,stage=="reuse",stage=="final")
    meta=metadata(pkg)
    require(meta.get('draft_screen') and meta['vocab']==151936,'Qwen3 screen')
    data=pkg/'data.bin'
    if stage=='screen':
        policies=['base',*POLICIES,'base']
        samples=screen
    elif stage=='confirm':
        policies=['base','reuse','reuse','base']
        samples=held+load(output/'reuse.txt',True)[1]
    elif stage=='final':
        policies=['base','reuse','reuse','base']
        samples=held
    elif stage=='reuse':
        policies=['base','28+0','reuse','reuse','28+0','base']
        samples=held
    else:
        require(stage=='validate','stage')
        selected=select(json.loads((output/'screen.json').read_text()))
        print('Frozen winner',selected,flush=True)
        policies=['base',selected,selected,'base']
        samples=held
    # Each fresh process warms with the same request. Time only infer()
    # including prefill, scoring the shortlist, verification and greedy decode.
    warm=request([21,17,12,22],5)
    reference=None
    records=[]
    for i,policy in enumerate(policies):
        cmd=[control,data] if policy=='base' else [candidate,data,*policy.split('+'),'0']
        if policy=='reuse':
            cmd=[candidate,data,'28','0','2']
        reverse=stage!='screen' and i>=len(policies)//2
        actual,stats=run(pkg,meta,cmd,[warm]+(samples[::-1] if reverse else samples))
        stride=4*meta['vocab']+len(warm)
        rows=[actual[j:j+stride] for j in range(0,len(actual),stride)]
        if reverse:
            rows[1:]=rows[:0:-1]
            stats[1:]=stats[:0:-1]
        if reference is None:
            reference=rows
        require(rows==reference,'divergence from E568')
        entry=dict(policy=policy,requests=stats[1:])
        records.append(entry)
        print(policy,'us',duration(entry),'full rows PASS',flush=True)
    with (output/(stage+'.json')).open('x') as f:
        json.dump(records,f,indent=2)
        f.write('\n')


def duration(entry):
    return sum(x['us'] for x in entry['requests'])


def select(records):
    require([r['policy'] for r in records]==['base',*POLICIES,'base'],'screen order')
    return min(records[1:-1],key=duration)['policy']


if __name__=='__main__':
    phase(*map(Path,sys.argv[1:6]),sys.argv[6])
