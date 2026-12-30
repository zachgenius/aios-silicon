"""Compare paired serial marker measurements, preserving the warmup boundary."""
import re
from pathlib import Path
from statistics import median
import sys

from hardware import need


PROMPTS=[(1,1),(32,1),(128,1),(32,8)]
SHORT=[(3,1),(5,1),(8,1),(1,32)]


def review(directory,tiles=False,short=False):
    control,candidate=(6,7) if tiles else (5,6)
    prefix='short' if short else 'tile' if tiles else 'timed'
    samples={control:[],candidate:[]}
    expected=None
    for tag in (f'{control}a',f'{candidate}a',f'{candidate}b',f'{control}b'):
        text=(directory/f'{prefix}-{tag}.log').read_text()
        rows=[s for s in text.splitlines() if s.startswith('AIOS')]
        need(rows[-1]=='AIOS DONE' and sum(x.startswith('AIOS IDS ') for x in rows)==9
             and sum(x.startswith('AIOS ROWCHECK ') for x in rows)==9,'incomplete frames')
        if expected is None:
            expected=rows
        need(rows==expected,'serial output changed')
        times=list(map(int,re.findall('^INFER_US ([0-9]+)$',text,re.M)))
        need(len(times)==9 and min(times)>0,'incomplete timing')
        samples[int(tag[0])].extend([times[1:5],times[5:]])
    for i,(prompt,outputs) in enumerate(SHORT if short else PROMPTS):
        a,b=([row[i] for row in samples[d]] for d in (control,candidate))
        print(prompt,outputs,'us',a,b,'median',median(a),median(b),
              'reduction %',round(100*(1-median(b)/median(a)),2))
    print('PASS four KVM batches, identical IDs and diagnostic checksums')


if __name__=='__main__':
    need(sys.argv[2:] in ([],['--tiles']),'usage: DIRECTORY [--tiles]')
    tiles=bool(sys.argv[2:])
    review(Path(sys.argv[1]),tiles)
    if tiles:
        review(Path(sys.argv[1]),tiles,short=True)
