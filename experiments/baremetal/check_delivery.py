"""Check streamed alternate disks and rejection after a valid live row."""
from pathlib import Path
import argparse,json,subprocess,sys
from hardware import need
from session_cases import PROMPTS
from review_sessions import load
from time_delivery import CASES


def check(args):
    from tokenizers import Tokenizer
    sessions,_=load(args.previous,True)
    gold=sessions['base-0']['data']
    tok=Tokenizer.from_file(str(args.package/'tokenizer.json'))
    expected=[list(gold[k+'24']['result'][0]) for k in CASES]
    cli=[sys.executable,'-B',Path(__file__).with_name('ask.py'),args.package,
         '--ssh',args.ssh,'--vmid',str(args.vmid),'--tokens','24']
    # A second invalid item must close the live session. The next invocation
    # also requires a stopped guest with the original boot slot restored.
    payload=''.join(json.dumps(r)+'\n' for r in [
        dict(prompt=PROMPTS[CASES[0]]),dict(prompt='invalid',tokens=65)])
    p=subprocess.run(cli+['--live'],input=payload,capture_output=True,text=True)
    need(p.returncode!=0 and 'length or EOS' in p.stderr and
         json.loads(p.stdout)['ids']==expected[0],'live rejection after first row')
    print('PASS rejected invalid follow-up after one correct result',flush=True)
    for flag in ('--defer-head','--verify4','--batch4'):
        p=subprocess.run(cli+['--stream',flag]+[PROMPTS[k] for k in CASES],
                         stdout=subprocess.PIPE,text=True,check=True)
        rows=[json.loads(r) for r in p.stdout.splitlines()]
        need([r['ids'] for r in rows]==expected,'streamed IDs')
        for r,ids in zip(rows,expected,strict=True):
            need(r['continuation']==tok.decode(ids,skip_special_tokens=False) and
                 ('verification' in r)==(flag!='--batch4'),'decoded text or mode')
        print('PASS',flag,'four complete streamed results equal E575',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('package',type=Path)
    cli.add_argument('previous',type=Path)
    cli.add_argument('--ssh',required=True)
    cli.add_argument('--vmid',type=int,required=True)
    check(cli.parse_args())
