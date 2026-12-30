"""Review E579–581 paired boots. Keep every measured boot including stalls."""
from pathlib import Path
from statistics import mean,median
import json,sys
from hardware import need
from confirm_boot import ORDER as CLIENT
from cold import ORDER,FLAT_ORDER,READER_ORDER,MARKS,LIMITS,reference


def split(r,mode):
    m=r['marks']
    tags=list(MARKS)
    if mode=='flat':
        tags[6:7]=['WEIGHTS','LOADED','FLAT64']
    if mode=='reader':
        tags[6:7]=['FLAT64','WEIGHTS','LOADED']
    need(r['mode']==mode and list(m)==tags and all(a<b for a,b in zip(list(m.values()),list(m.values())[1:])),
         'time or marker order')
    def ms(start,end):
        return (m[end]-m[start])/1e6
    need(abs(ms('start','READY')-r['boot_us']/1000)<20,'boot accounting')
    rows=r['reports']
    need(tuple(t[0] for t in rows)==LIMITS and
         all(len(t)==5 and min(t[1:4])>0 and t[4]=={1:795193889,24:382397959}[t[0]] for t in rows),
         'request schedule or final score')
    first=r['first_us']/1000
    wall=r['wall_us']/1000
    total=sum(sum(t[1:4]) for t in rows)/1000
    need(total<=ms('READY','end')+1 and first<wall and wall>=ms('controller','restored'),'session accounting')
    prefill=mean(t[2] for t in rows if t[0]==1)/1000
    step=(mean(t[2] for t in rows if t[0]==24)-1000*prefill)/23000
    return dict(guard=ms('controller','start'),start=ms('start','launched'),
                before_loader=ms('launched','LOADER'),loader_to_ready=ms('LOADER','READY'),
                weight_read=ms('WEIGHTS','LOADED') if 'WEIGHTS' in m else None,
                ready=ms('start','READY'),prefill=prefill,extra_token=step,
                first=first,wall=wall,restore=ms('end','restored'),
                other=wall-ms('controller','restored'))


def review(root):
    for folder,order in [('logs',ORDER),('pair',FLAT_ORDER),('reader',READER_ORDER)]:
        sub=root/folder
        reference(sub)
        results=[]
        for i,mode in enumerate(order):
            stats=split(json.loads((sub/f'{i}.json').read_text()),mode)
            print(folder,i,mode,'ms',' '.join(f'{k}={v:.3f}' for k,v in stats.items() if v is not None))
            results.append(stats)
        if folder=='logs':
            print('cold median ms', {k:round(median(s[k] for s in results),3)
                                     for k in results[0] if k!='weight_read'})
            continue  # The 34.9 s firmware outlier prevents attributing differences to decode.
        for key in ('first','ready','wall'):
            a=mean(results[i][key] for i in (0,3))
            b=mean(results[i][key] for i in (1,2))
            print(folder,key,'ms',round(a,3),round(b,3),'saved %',round((1-b/a)*100,2))
    timings=[]
    for i,mode in enumerate(CLIENT):
        row=json.loads((root/'confirm'/f'{i}.json').read_text())
        times=row['arrival_us']
        need(row['mode']==mode and row['lengths']==[24,24,24,24,8,64,4,24] and
             len(times)==8 and sorted(times)==times and 0<times[0]<times[-1]<=row['wall_us'],'client result')
        print('client',mode,'arrival us',times,'exit',row['wall_us'])
        timings.append([times[0],times[-1],row['wall_us']])
    for name,values in zip(('first','last','exit'),zip(*timings),strict=True):
        a,b=mean(values[1:3]),mean(values[::3])
        print('client',name,'mean us',a,b,'saved %',round(100*(1-b/a),2))
    live=json.loads((root/'confirm'/'live-reader.json').read_text())
    v=live['latency_us']
    need(live['mode']=='reader' and live['delays']==[0,.25,1,.25,7,.25] and
         live['outputs']==[24,24,24,24,24,4] and len(v)==6 and min(v)>0 and
         live['total_us']>=sum(v)+8500000,'live schedule')
    print('live reader us',v,'warm median',median(v[1:4]),'wall',live['total_us'])
    print('PASS 4 streaming client boots, 32 checked continuations')
    print('PASS 12 cold boots and 60 response checks across three paired trials')


if __name__=='__main__':
    review(Path(sys.argv[1]))
