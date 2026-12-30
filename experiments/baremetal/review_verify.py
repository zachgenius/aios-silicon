"""Review E571 matched request timings and independently replay greedy decisions."""
from pathlib import Path
import sys
from statistics import median
from hardware import need
from verify_cases import read,PROMPTS,NATURAL,replay


def parse(path,records,verify):
    lines=iter(path.read_text().splitlines())
    def numbers(tag):
        line=next(lines)
        need(line.startswith(tag+' '),tag)
        return tuple(map(int,line[len(tag)+1:].split()))
    results=[]
    for prompt,limit in records:
        need(next(lines)=='AIOS INFER','start')
        us,=numbers('INFER_US')
        ids=numbers('AIOS IDS')
        checksum,=numbers('AIOS ROWCHECK')
        need(us>0 and len(ids)==limit and all(0<=i<151936 for i in ids),'response')
        counters=replay(prompt,ids)
        if verify:
            need(numbers('AIOS VERIFY')==counters,'proposal counters')
        results.append((us,ids,checksum,counters))
    need(list(lines)==['AIOS DONE'],'termination')
    return results


def review(folder):
    records=read(folder/'verify571.txt')
    n=len(PROMPTS)
    runs={'base':[],'verify':[]}
    gold=None
    for tag in ('base-a','verify-a','verify-b','base-b'):
        variant=tag.split('-')[0]
        answers=parse(folder/f'{tag}.log',records,variant=='verify')
        if gold is None:
            gold=[row[1:] for row in answers]
        need(gold==[row[1:] for row in answers],'ID or checksum mismatch')
        need(gold[1:1+n]==gold[1+n:][::-1],'isolation')
        times=[row[0] for row in answers[1:]]
        runs[variant].extend((times[:n],times[n:][::-1]))
    def report(name,indices):
        base,trial=([sum(sample[i] for i in indices) for sample in samples] for samples in runs.values())
        hist=[sum(gold[1+i][-1][j] for i in indices) for j in range(5)]
        blocks=sum(hist[:4])
        used=sum((i+1)*x for i,x in enumerate(hist[:4]))
        print(name,'us',base,trial,'medians',median(base),median(trial),
              'saving %',round(100*(1-median(trial)/median(base)),2),
              'commits 1..4',hist[:4],'matches',hist[4],'of',blocks*3,'discarded',4*blocks-used)
    for i,(name,_) in enumerate(PROMPTS):
        report(name,[i])
    report('ordinary',range(NATURAL))
    report('repetition controls',range(NATURAL,n))
    # Post-hoc sensitivity check. The model repeated its English output
    # instead of completing the French translation request.
    report('ordinary without translation (post hoc)',
           [i for i in range(NATURAL) if PROMPTS[i][0]!='translation'])
    print('PASS four boots, 84 responses including warmup, all IDs, checksums and proposal counts')


if __name__=='__main__':
    review(Path(sys.argv[1]))
