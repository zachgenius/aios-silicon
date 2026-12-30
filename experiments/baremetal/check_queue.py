"""Exercise the Mac JSONL client against E575 control IDs, including an EOS and a replay."""
from pathlib import Path
import argparse,json,subprocess,sys,tempfile
from hardware import need
from review_sessions import load
from session_cases import PROMPTS


def check(args):
    from tokenizers import Tokenizer
    sessions,_=load(args.folder,True)
    reference=sessions['base-0']['data']
    tokenizer=Tokenizer.from_file(str(args.package/'tokenizer.json'))
    cases=[('story',8),('zh',24),('code',64),('ar',4),('math',24),('story',8)]
    queue=[]
    expected=[]
    for label,limit in cases:
        ids=list(reference[label+str(limit)]['result'][0])
        row=dict(prompt=PROMPTS[label],tokens=limit)
        if label=='zh':
            # A returned ID supplies only the stopping condition.
            row['eos']=ids[3]
            ids=ids[:ids.index(row['eos'])+1]
        queue.append(row)
        expected.append(ids)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'requests.jsonl'
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in queue))
        cli=[sys.executable,'-B',Path(__file__).with_name('ask.py'),args.package,
             '--ssh',args.ssh,'--vmid',str(args.vmid),'--requests',path]
        for mode in ([],['--defer-head']):
            text=subprocess.check_output(cli+mode,text=True)
            records=[json.loads(line) for line in text.splitlines()]
            need([r['ids'] for r in records]==expected,'E575 reference IDs')
            need(all(r['continuation']==tokenizer.decode(ids,skip_special_tokens=False)
                     for r,ids in zip(records,expected,strict=True)),'continuation')
            need(records[0]==records[-1] and all(('verification' in r)==bool(mode) for r in records),
                 'request isolation or mode')
            print('PASS',mode or 'base','JSONL queue, EOS, replay and text, lengths',list(map(len,expected)),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('package',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--ssh',required=True)
    cli.add_argument('--vmid',type=int,required=True)
    check(cli.parse_args())
