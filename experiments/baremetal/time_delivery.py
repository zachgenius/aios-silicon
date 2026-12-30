"""Time whole response delivery on the Mac from client launch through cleanup."""
import argparse,json,subprocess,sys,tempfile,time
from pathlib import Path
from hardware import need
from review_sessions import load
from session_cases import PROMPTS

CASES=['story','code','zh','math']
ORDER=['buffered','stream','stream','buffered']


def measure(args):
    from tokenizers import Tokenizer
    sessions,_=load(args.previous,True)
    gold=sessions['base-0']['data']
    tokenizer=Tokenizer.from_file(str(args.package/'tokenizer.json'))
    expected=[]
    for key in CASES:
        ids=list(gold[key+'24']['result'][0])
        expected.append(dict(ids=ids,continuation=tokenizer.decode(ids,skip_special_tokens=False)))
    mode=ORDER[args.index]
    dest=args.folder/f'delivery-{args.index}.json'
    need(not dest.exists(),'existing measurement')
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'requests.jsonl'
        path.write_text(''.join(json.dumps(dict(prompt=PROMPTS[k],tokens=24))+'\n' for k in CASES))
        cmd=[sys.executable,'-B',args.client,args.package,'--ssh',args.ssh,'--vmid',str(args.vmid),
             '--requests',path]+(['--stream'] if mode=='stream' else [])
        start=time.monotonic_ns()
        times=[]
        actual=[]
        with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
            for line in p.stdout:
                times.append((time.monotonic_ns()-start)//1000)
                actual.append(json.loads(line))
            need(p.wait()==0,'session failed')
        wall=(time.monotonic_ns()-start)//1000
    need(actual==expected,'E575 IDs or text changed')
    record=dict(mode=mode,received_us=times,wall_us=wall)
    with dest.open('x') as f:
        json.dump(record,f)
    print('PASS',args.index,record,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('package',type=Path)
    cli.add_argument('previous',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('index',type=int,choices=range(4))
    cli.add_argument('--client',type=Path,default=Path(__file__).with_name('ask.py'))
    cli.add_argument('--ssh',required=True)
    cli.add_argument('--vmid',type=int,required=True)
    measure(cli.parse_args())
