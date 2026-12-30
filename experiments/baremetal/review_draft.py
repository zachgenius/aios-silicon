"""Replay E572 counts and estimate the observed cost of proposing and verifying."""
from pathlib import Path
from statistics import mean
import json,sys
from compare import require
from screen_draft import load,select,duration
from draft_width import ORDER


def summarize(group,limits):
    baseline=mean(duration(r) for r in group if r['policy']=='base')
    for row in group:
        cases=row['requests']
        require([c['outputs'] for c in cases]==limits and all(c['us']>0 for c in cases),'workload')
        print(row['policy'],'total us',duration(row),'per request',[c['us'] for c in cases])
        if row['policy']=='base':
            continue
        for c in cases:
            hist=c['hist']
            blocks=sum(hist)
            require(len(hist)==4 and min(hist)>=0 and 0<blocks and
                    blocks-hist[0]<=c['covered']<=blocks and
                    c['matched']==sum(k*v for k,v in enumerate(hist)) and
                    1<=c['outputs']-blocks-c['matched']<=4 and
                    c['us']>=c['draft']+c['verify'] and min(c['draft'],c['verify'])>0,'counters')
            if row['policy'] in ('28+0','reuse') or row['policy'].isdigit():
                require(blocks-hist[0]==c['covered'],'full body should match every covered first ID')
        hist=[sum(c['hist'][k] for c in cases) for k in range(4)]
        n=sum(hist)
        matched=sum(c['matched'] for c in cases)
        draft=sum(c['draft'] for c in cases)
        verify=sum(c['verify'] for c in cases)
        print('  hist',hist,'matched',matched,'of',3*n,'first hits',n-hist[0],
              'covered',sum(c['covered'] for c in cases),'of',n,'positions/block',round(1+matched/n,3))
        print('  proposal stage us',draft,'verification stage us',verify,'total/base',round(duration(row)/baseline,3))
    return baseline


def review(root):
    screen,held=load(root/'cases.txt')
    records=json.loads((root/'screen.json').read_text())
    winner=select(records)
    print('Screen')
    summarize(records,[16]*len(screen))
    print('Selected',winner,'by total request time before validation')
    records=json.loads((root/'validate.json').read_text())
    require([r['policy'] for r in records]==['base',winner,winner,'base'],'validation order')
    base=summarize(records,[24]*len(held))
    runs=records[1:3]
    for a,b in zip(*(r['requests'] for r in runs),strict=True):
        require(a['hist']==b['hist'] and a['covered']==b['covered'],'nondeterminism')
    total=mean(map(duration,runs))
    print('Held-out totals us',base,total,'ratio',round(total/base,3))
    print('PASS E572 frozen workload, selection, timing and counters')
    _,fresh=load(root/'reuse.txt',True)
    records=json.loads((root/'reuse.json').read_text())
    require([r['policy'] for r in records]==['base','28+0','reuse','reuse','28+0','base'],'reuse order')
    print('E573 full body with and without reuse')
    base=summarize(records,[24]*len(fresh))
    for requests in zip(*(r['requests'] for r in records[1:5]),strict=True):
        require(len({(tuple(r['hist']),r['covered']) for r in requests})==1,'different proposals')
    cold=mean(duration(r) for r in (records[1],records[4]))
    reuse=mean(duration(r) for r in records[2:4])
    print('Fresh totals us',base,cold,reuse,'reuse/base',round(reuse/base,3),
          'reuse/recompute',round(reuse/cold,3))
    print('PASS E573 identical draft counts, paired measurement')
    records=json.loads((root/'width.json').read_text())
    require([r['policy'] for r in records]==ORDER,'width order')
    print('E573 calibration sensitivity')
    base=summarize(records,[16]*len(screen))
    choices={}
    for a,b in zip(records[1:4],records[6:3:-1]):
        require(a['policy']==b['policy'],'width pairing')
        for x,y in zip(a['requests'],b['requests'],strict=True):
            require(x['hist']==y['hist'] and x['covered']==y['covered'],'width counts')
        choices[a['policy']]=mean((duration(a),duration(b)))
        print('buckets',a['policy'],'mean us',mean((duration(a),duration(b))),
              'ratio',round(mean((duration(a),duration(b)))/base,3))


    require(min(choices,key=choices.get)=='16384','selected width')
    print('E573 frozen width 16384')
    _,final=load(root/'final.txt',final=True)
    records=json.loads((root/'final.json').read_text())
    require([r['policy'] for r in records]==['base','reuse','reuse','base'],'final order')
    base=summarize(records,[24]*len(final))
    for a,b in zip(records[1]['requests'],records[2]['requests'],strict=True):
        require(a['hist']==b['hist'] and a['covered']==b['covered'],'final counts')
    total=mean(duration(r) for r in records[1:3])
    print('Final totals us',base,total,'ratio',round(total/base,4))
    print('PASS E573 shortlist sweep and independent final workload')
    confirm=json.loads((root/'confirm.json').read_text())
    require([r['policy'] for r in confirm]==['base','reuse','reuse','base'],'confirmation order')
    base2=summarize(confirm,[24]*(len(held)+len(fresh)))
    total2=mean(duration(r) for r in confirm[1:3])
    print('Retest totals us',base2,total2,'ratio',round(total2/base2,4))
    wins=0
    for group in (records,confirm):
        for a,b,c,d in zip(*(r['requests'] for r in group),strict=True):
            require(b['hist']==c['hist'] and b['covered']==c['covered'],'retest counts')
            wins+=b['us']+c['us']<a['us']+d['us']
    print('Combined means us',base+base2,total+total2,'saving %',
          round(100*(1-(total+total2)/(base+base2)),2),'faster prompts',wins,'of',len(held)+len(fresh)+len(final))


if __name__=='__main__':
    review(Path(sys.argv[1]))
