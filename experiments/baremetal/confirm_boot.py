"""End-to-end launch to complete answers. Preserve E575 references and prompt order."""
import argparse,json,subprocess,sys,tempfile,time
from pathlib import Path
from hardware import need
from session_cases import PROMPTS
from review_sessions import load
from time_delivery import CASES

ORDER=('reader','base','base','reader')


def confirm(args):
    from tokenizers import Tokenizer
    sessions,_=load(args.previous,True)
    gold=sessions['base-0']['data']
    tok=Tokenizer.from_file(str(args.package/'tokenizer.json'))
    queue=[]
    expected=[]
    for name in CASES+['ar','es','zh','story']:
        limit={'ar':8,'es':64}.get(name,24)
        row=dict(prompt=PROMPTS[name],tokens=limit)
        ids=list(gold[name+str(limit)]['result'][0])
        if len(queue)==6:
            row['eos']=ids[3]
            ids=ids[:ids.index(ids[3])+1]
        queue.append(row)
        expected.append(dict(ids=ids,continuation=tok.decode(ids,skip_special_tokens=False)))
    args.folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'inputs.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in queue))
        for i,mode in enumerate(ORDER):
            dest=args.folder/f'{i}.json'
            need(not dest.exists(),'new capture required')
            cmd=[sys.executable,'-B',Path(__file__).with_name('ask.py'),args.package,'--ssh',args.ssh,
                 '--vmid',str(args.vmid),'--stream','--requests',path]
            if mode=='reader':
                cmd.append('--virtio-read')
            start=time.monotonic_ns()
            times=[]
            results=[]
            with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
                for line in p.stdout:
                    times.append((time.monotonic_ns()-start)//1000)
                    results.append(json.loads(line))
                need(p.wait()==0,'client error')
            wall=(time.monotonic_ns()-start)//1000
            need(results==expected and results[0]==results[-1],'complete client responses')
            result=dict(mode=mode,arrival_us=times,wall_us=wall,lengths=[len(r['ids']) for r in results])
            with dest.open('x') as f:
                json.dump(result,f)
            print('PASS',i,result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('package',type=Path)
    cli.add_argument('previous',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--ssh',required=True)
    cli.add_argument('--vmid',type=int,required=True)
    confirm(cli.parse_args())
