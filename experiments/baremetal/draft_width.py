"""E573 shortlist sensitivity on calibration inputs only."""
from pathlib import Path
import json,sys
from check_draft import run,request
from compare import metadata,require
from screen_draft import load,duration

ORDER=['base','1024','4096','16384','16384','4096','1024','base']


def sweep(pkg,control,directory,out):
    meta=metadata(pkg)
    data=pkg/'data.bin'
    cases,_=load(out/'cases.txt')
    require(meta.get('draft_screen') and meta['vocab']==151936,'screen')
    reference=None
    records=[]
    for i,policy in enumerate(ORDER):
        cmd=[control,data] if policy=='base' else [directory/policy/'host',data,'28','0','2']
        reverse=i>=4
        raw,rows=run(pkg,meta,cmd,[request([21,17,12,22],5)]+(cases[::-1] if reverse else cases))
        stride=len(cases[0])+4*meta['vocab']
        results=[raw[j:j+stride] for j in range(0,len(raw),stride)]
        if reverse:
            results[1:]=results[:0:-1]
            rows[1:]=rows[:0:-1]
        if reference is None:
            reference=results
        require(results==reference,'width changed greedy result')
        record=dict(policy=policy,requests=rows[1:])
        records.append(record)
        print('PASS',policy,duration(record),'us',flush=True)
    with (out/'width.json').open('x') as f:
        json.dump(records,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    sweep(*map(Path,sys.argv[1:]))
