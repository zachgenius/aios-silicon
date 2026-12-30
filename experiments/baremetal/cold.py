"""Decompose first-response latency on the existing E568 and E574 images."""
from pathlib import Path
import argparse,hashlib,json,time
from hardware import need
from ask import frames,remote_command
from delivery import connection
from session_cases import PROMPTS,TOKENIZER

ORDER=('base','defer','defer','base')
READER_ORDER=('base','reader','reader','base')
FLAT_ORDER=('base','flat','flat','base')
LIMITS=(24,1,24,1,24)
MARKS=['controller','config','checked','start','launched','LOADER','EXIT_OK','READY','end','restored']


def reference(folder):
    raw=(folder/'reference.json').read_bytes()
    need(hashlib.sha256(raw).hexdigest()=='e6f5bd2b35a64ce107ef0e88f5dd3c7390feff0064e4595d9a3077cd901d2229',
         'original E575 story reference')
    return json.loads(raw)


def prepare(previous,root):
    from review_sessions import load
    sessions,_=load(previous,True)
    ids,checksum=sessions['base-0']['data']['story24']['result']
    for name in ('logs','pair','reader'):
        folder=root/name
        folder.mkdir(parents=True)
        (folder/'reference.json').write_text(json.dumps(dict(ids=ids,checksum=checksum)))
        reference(folder)


def capture(args):
    from tokenizers import Tokenizer
    dest=args.folder/f'{args.index}.json'
    need(not dest.exists(),'new capture required')
    base=reference(args.folder)
    mode=(READER_ORDER if args.virtio_read else FLAT_ORDER if args.flat else ORDER)[args.index]
    raw=(args.package/'tokenizer.json').read_bytes()
    need(hashlib.sha256(raw).hexdigest()==TOKENIZER,'tokenizer')
    tok=Tokenizer.from_str(raw.decode())
    queue=[(PROMPTS['story'],n,None) for n in LIMITS]
    requests=frames(queue,tok,151936,False)
    header=[requests,False,False,mode=='defer','cold',False,mode in ('flat','reader'),mode=='reader']
    cmd=remote_command(args.ssh,args.vmid)
    first=None
    stamps={}
    rows=[]
    start=time.monotonic_ns()
    with connection(cmd,header) as p:
        for line in p.stdout:
            now=time.monotonic_ns()
            if line.startswith('STAMP '):
                _,tag,ns=line.split()
                need(tag not in stamps,'duplicate timestamp')
                stamps[tag]=int(ns)
            else:
                if line.startswith('AIOS ROWCHECK') and first is None:
                    first=now
                rows.append(line)
    done=time.monotonic_ns()
    need(first is not None,'missing first result')
    t=iter(rows)
    def number(tag):
        s=next(t).split()
        need(s[0]==tag,tag)
        return [int(v) for v in s[1:]]
    boot,=number('BOOT_US')
    reports=[]
    for limit in LIMITS:
        need(next(t)=='AIOS INFER\n','infer')
        us,=number('INFER_US')
        line=next(t)
        need(line.startswith('AIOS IDS ') and list(map(int,line.split()[2:]))==base['ids'][:limit],'IDs')
        line=next(t)
        need(line.startswith('AIOS ROWCHECK '),'row')
        checksum=int(line.split()[2])
        if limit==24:
            need(checksum==base['checksum'],'score mismatch')
        if mode=='defer':
            need(next(t).startswith('AIOS VERIFY '),'verification')
        before,after=number('OVERHEAD_US')
        reports.append([limit,before,us,after,checksum])
    need(list(t)==['AIOS DONE\n'],'termination')
    result=dict(mode=mode,marks=stamps,reports=reports,boot_us=boot,first_us=(first-start)//1000,wall_us=(done-start)//1000)
    with dest.open('x') as f:
        json.dump(result,f)
    print(args.index,result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('package',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('index',type=int,choices=range(4),nargs='?')
    cli.add_argument('--prepare',action='store_true')
    cli.add_argument('--virtio-read',action='store_true')
    cli.add_argument('--flat',action='store_true')
    cli.add_argument('--ssh')
    cli.add_argument('--vmid',type=int)
    args=cli.parse_args()
    if args.prepare:
        prepare(args.package,args.folder)
    else:
        need(args.ssh and args.vmid and args.index is not None and not (args.flat and args.virtio_read),'boot arguments')
        capture(args)
