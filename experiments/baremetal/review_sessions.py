"""Check E575 responses before reporting matched KVM request and lifecycle times."""
from pathlib import Path
from statistics import mean,median
import hashlib,json,sys
from hardware import need
from session_cases import PROMPTS,LIMITS,GROUP,schedule

DIGEST='8802898c03b05a8cef57ee486c61547f92e84d57d8a85a447218faa818b61a75'


def parse(text,names,rows,defer):
    lines=iter(text.splitlines())
    def nums(key,count):
        parts=next(lines,'').split()
        prefix=key.split()
        need(parts[:len(prefix)]==prefix and len(parts)==len(prefix)+count,key)
        values=tuple(map(int,parts[len(prefix):]))
        need(min(values)>=0,key)
        return values
    boot,=nums('BOOT_US',1)
    requests={}
    for name in names:
        width,limit,eos,*prompt=map(int,rows[name].split())
        need(width==len(prompt) and eos==0xffffffff and width+limit<=513,'fixed request')
        need(next(lines,'')=='AIOS INFER','begin')
        us,=nums('INFER_US',1)
        ids=nums('AIOS IDS',limit)
        checksum,=nums('AIOS ROWCHECK',1)
        need(us>0 and max(ids)<151936 and checksum<2**32,'invalid result')
        stats=()
        if defer:
            stats=nums('AIOS VERIFY',5)
            blocks=sum(stats[:4])
            used=sum((j+1)*x for j,x in enumerate(stats[:4]))
            need(used==blocks+stats[4] and 1<=limit-used<=4 and
                 (not blocks or used-max(j+1 for j,x in enumerate(stats[:4]) if x)<=limit-5),
                 'impossible commit histogram')
        pre,post=nums('OVERHEAD_US',2)
        requests[name]=dict(before=pre,us=us,after=post,result=(ids,checksum),stats=stats)
    need(next(lines,'')=='AIOS DONE','end')
    wall,=nums('SESSION_US',1)
    service=sum(r['before']+r['us']+r['after'] for r in requests.values())
    need(not list(lines) and wall>=boot+service and boot>0,'session accounting')
    return dict(wall=wall,boot=boot,service=service,data=requests)


def load(folder,complete):
    raw=(folder/'cases.json').read_bytes()
    need(hashlib.sha256(raw).hexdigest()==DIGEST,'E575 frozen fixtures')
    rows=json.loads(raw)
    gold={}
    counters={}
    sessions={}
    for stage in (['length','sessions'] if complete else ['length']):
        for key,mode,names in schedule(rows,stage):
            session=parse((folder/(key+'.log')).read_text(),names,rows,mode=='defer')
            sessions[key]=session
            for name,r in session['data'].items():
                need(gold.setdefault(name,r['result'])==r['result'],f'{key} {name} ID or checksum')
                if mode=='defer':
                    need(counters.setdefault(name,r['stats'])==r['stats'],f'{key} {name} counters')
    for label in [*PROMPTS,'ctx128_','ctx384_']:
        ids=gold[label+'64'][0]
        for limit in (LIMITS if label in PROMPTS else (8,)):
            need(gold[label+str(limit)][0]==ids[:limit],'greedy prefix '+label)
    print('PASS',len(sessions),'boots',sum(len(s['data']) for s in sessions.values()),
          'responses, matched IDs, row checksums, counters and greedy prefixes')
    return sessions,counters


def review(folder,complete=True):
    sessions,counters=load(folder,complete)
    pair=[[sessions[k]['data'] for k in keys] for keys in (('base-0','base-3'),('defer-1','defer-2'))]
    names=list(pair[0][0])[1:]
    def report(label,group):
        sums=[[sum(run[name]['us'] for name in group) for run in runs] for runs in pair]
        a,b=map(mean,sums)
        wins=sum(sum(r[k]['us'] for r in pair[1])<sum(r[k]['us'] for r in pair[0]) for k in group)
        hist=[sum(counters[k][i] for k in group) for i in range(5)]
        n=sum(hist[:4])
        print(label,'us',*sums,'means',a,b,'saved %',round(100*(1-b/a),2),
              'wins',wins,'of',len(group),'matches',hist[4],'of',3*n,'waste',3*n-hist[4])
    for k in names:
        report(k,[k])
    for limit in LIMITS:
        report('tokens='+str(limit),[label+str(limit) for label in PROMPTS])
    for label in PROMPTS:
        report(label,[label+str(limit) for limit in LIMITS])
    report('short inputs',names[:24])
    report('long inputs',names[24:])
    report('all',names)
    # Post hoc sensitivity only. Repeated continuations can be easy proposals.
    distinct={}
    for key in names:
        if key.endswith('64'):
            ids=pair[0][0][key]['result'][0]
            distinct[key]=len({ids[i:i+4] for i in range(len(ids)-3)})
    print('distinct consecutive groups of four out of 61',distinct)
    varied=[k for k,v in distinct.items() if v>=50]
    if varied:
        report('64 outputs with >=50 unique groups (post hoc)',varied)
    # The longer request shares the same greedy prefix. Subtract two
    # separately timed requests to estimate the cost after initial prefill.
    for labels,short in ((list(PROMPTS),4),(['ctx128_','ctx384_'],8)):
        extra=[[sum(r[label+'64']['us']-r[label+str(short)]['us'] for label in labels)
                for r in runs] for runs in pair]
        a,b=map(mean,extra)
        print('increment',short,'to 64 over',len(labels),'prefixes us',*extra,
              'mean us per extra token',round(a/len(labels)/(64-short),1),
              round(b/len(labels)/(64-short),1),'saved %',round(100*(1-b/a),2))
    for key,s in sessions.items():
        print(key,'us wall, boot, service, other',s['wall'],s['boot'],s['service'],
              s['wall']-s['boot']-s['service'])
    print('median boot us',median(s['boot'] for s in sessions.values()))
    for group in (names[:24],names[24:]):
        samples=[run[k] for runs in pair for run in runs for k in group]
        print(len(samples),'requests, median before/after us',
              *(median(r[f] for r in samples) for f in ('before','after')))
    if complete:
        for mode in ('base','defer'):
            one=[sessions[f'{mode}-one-{k}'] for k in GROUP]
            four=sessions[mode+'-four']
            a=sum(s['wall'] for s in one)
            b=four['wall']
            print(mode,'same four prompts us',a,b,'saved %',round(100*(1-b/a),2),
                  'service',sum(s['service'] for s in one),four['service'])


if __name__=='__main__':
    review(Path(sys.argv[1]),sys.argv[2:]!=['--length-only'])
