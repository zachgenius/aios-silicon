"""Validate the experiment order and report delivery separately from shutdown."""
from pathlib import Path
import json,sys
from statistics import mean,median
from hardware import need
from time_delivery import CASES,ORDER
from time_live import DELAYS


def review(folder):
    runs={k:[] for k in ORDER}
    for i,mode in enumerate(ORDER):
        r=json.loads((folder/f'delivery-{i}.json').read_text())
        rows=r['received_us']
        wall=r['wall_us']
        need(r['mode']==mode and len(rows)==len(CASES) and
             0<rows[0]<=rows[-1]<=wall and sorted(rows)==rows,'queue timing')
        print(mode,'arrival us',rows,'exit us',wall)
        runs[mode].append((rows[0],rows[-1],wall))
    for i,phase in enumerate(('first','last','exit')):
        a,b=[mean(row[i] for row in group) for group in runs.values()]
        print(phase,'mean us',a,b,'saved %',round(100*(1-b/a),2))
    for mode in ('base','defer'):
        r=json.loads((folder/f'live-{mode}.json').read_text())
        times=r['latency_us']
        need(r['mode']==mode and r['delays']==DELAYS and r['outputs']==[24,24,24,24,24,4] and
             len(times)==len(DELAYS) and min(times)>0 and
             r['total_us']>=sum(times)+1_000_000*sum(DELAYS),'live timing')
        print(mode,'latencies us',times,'median warm 24 us',median(times[1:4]),
              'restart us',times[4],'EOS us',times[5],'wall us',r['total_us'])
    print('PASS delivery order, lengths, timestamps and session accounting')


if __name__=='__main__':
    review(Path(sys.argv[1]))
