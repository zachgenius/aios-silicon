"""Time complete Mac-client sessions for E571 or E574, including SSH and VM lifecycle."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from statistics import median
from hardware import need
from verify_cases import LIMIT,NATURAL,PROMPTS


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('package',type=Path)
    cli.add_argument('--ssh',required=True)
    cli.add_argument('--vmid',required=True,type=int)
    cli.add_argument('--defer-head',action='store_true',help='Use the E574 prompts, length and deferred vocabulary image')
    args=cli.parse_args()
    if args.defer_head:
        from draft_cases import FINAL
        prompts,limit,option=FINAL,24,'--defer-head'
    else:
        prompts,limit,option=[text for _,text in PROMPTS[:NATURAL]],LIMIT,'--verify4'
    print('candidate',option,'requests',len(prompts),'outputs',limit,flush=True)
    client=[sys.executable,'-B',Path(__file__).with_name('ask.py'),args.package,
            '--ssh',args.ssh,'--vmid',str(args.vmid),'--tokens',str(limit)]
    times={'base':[],'verify':[]}
    gold=None
    for mode in ('base','verify','verify','base'):
        cmd=client+([option] if mode=='verify' else [])+prompts
        start=time.monotonic_ns()
        result=subprocess.run(cmd,stdout=subprocess.PIPE,text=True,check=True)
        elapsed=(time.monotonic_ns()-start)/1e9
        rows=[json.loads(line) for line in result.stdout.splitlines()]
        need(len(rows)==len(prompts) and all(len(r['ids'])==limit for r in rows),'client response')
        output=[(r['ids'],r['continuation']) for r in rows]
        if gold is None:
            gold=output
        need(output==gold,'client mismatch')
        if mode=='verify':
            print('blocks, matches, discarded rows',
                  [sum(r['verification'][key] for r in rows) for key in ('blocks','matched','discarded_rows')])
        print(mode,'wall seconds',round(elapsed,4),flush=True)
        times[mode].append(elapsed)
    a,b=map(median,times.values())
    print('PASS matched sessions, median seconds',round(a,4),round(b,4),'saving %',round(100*(1-b/a),2))


if __name__=='__main__':
    main()
