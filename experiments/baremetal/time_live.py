"""Feed fresh requests only after seeing the preceding complete result."""
import argparse,json,select,subprocess,sys,time
from pathlib import Path
from hardware import need
from review_sessions import load
from session_cases import PROMPTS
from time_delivery import CASES

DELAYS=[0,.25,1,.25,7,.25]
NAMES=CASES+['story','zh']


def measure(args):
    from tokenizers import Tokenizer
    sessions,_=load(args.previous,True)
    gold=sessions['base-0']['data']
    tokenizer=Tokenizer.from_file(str(args.package/'tokenizer.json'))
    mode='reader' if args.virtio_read else 'defer' if args.defer_head else 'base'
    dest=args.folder/f'live-{mode}.json'
    need(not dest.exists(),'existing run')
    cmd=[sys.executable,'-B',Path(__file__).with_name('ask.py'),args.package,
         '--ssh',args.ssh,'--vmid',str(args.vmid),'--live']
    if args.virtio_read:
        cmd.append('--virtio-read')
    if args.defer_head:
        cmd.append('--defer-head')
    times=[]
    replies=[]
    start=time.monotonic_ns()
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        for i,(key,delay) in enumerate(zip(NAMES,DELAYS,strict=True)):
            ids=list(gold[key+'24']['result'][0])
            item=dict(prompt=PROMPTS[key],tokens=24)
            if i==len(NAMES)-1:
                item['eos']=ids[3]
                ids=ids[:ids.index(item['eos'])+1]
            frame=(json.dumps(item)+'\n').encode()
            time.sleep(delay)
            sent=time.monotonic_ns() if i else start
            p.stdin.write(frame)
            p.stdin.flush()
            need(select.select([p.stdout],[],[],60)[0],'response timeout')
            raw=p.stdout.readline()
            elapsed=(time.monotonic_ns()-sent)//1000
            need(raw,'missing response')
            row=json.loads(raw)
            need(row['ids']==ids and row['continuation']==tokenizer.decode(ids,skip_special_tokens=False)
                 and ('verification' in row)==args.defer_head,'reference changed')
            times.append(elapsed)
            replies.append(row)
            print(mode,key,'delay',delay,'response us',elapsed,flush=True)
        p.stdin.close()
        need(not p.stdout.read() and p.wait()==0,'unexpected result or session failure')
    need(replies[0]==replies[4],'replay after idle')
    record=dict(mode=mode,delays=DELAYS,latency_us=times,outputs=[len(r['ids']) for r in replies],
                total_us=(time.monotonic_ns()-start)//1000)
    with dest.open('x') as f:
        json.dump(record,f)
    print('PASS live input, original E575 responses, replay and EOS',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('package',type=Path)
    cli.add_argument('previous',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--ssh',required=True)
    cli.add_argument('--vmid',type=int,required=True)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--defer-head',action='store_true')
    mode.add_argument('--virtio-read',action='store_true')
    measure(cli.parse_args())
