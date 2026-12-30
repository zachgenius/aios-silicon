"""Compare grouped responses with the corresponding individual KVM frames."""
from pathlib import Path
import sys
from statistics import median
from hardware import need


def parse(path,batched):
    lines=iter(path.read_text().splitlines())
    def numbers(tag):
        line=next(lines)
        need(line.startswith(tag+' '),tag)
        return tuple(map(int,line[len(tag)+1:].split()))
    results=[]
    timings=[]
    for group in range(7):
        times=[]
        answers=[]
        for lane in range(1 if batched else 4):
            need(next(lines)=='AIOS INFER','marker')
            if not batched and group==6 and lane==2:
                need(next(lines)=='AIOS REJECT 2','expected rejection')
                answers.append((2,(),None))
                continue
            us,=numbers('INFER_US')
            need(us>0,'clock')
            times.append(us)
            ids=numbers('AIOS IDS')
            if batched:
                for j in range(4):
                    index,n,status=numbers('AIOS LANE')
                    need(index==j and 0<=n<=len(ids),'lane extent')
                    row=None if status else numbers('AIOS ROWCHECK')
                    answers.append((status,ids[:n],row))
                    ids=ids[n:]
                need(not ids,'trailing IDs')
            else:
                answers.append((0,ids,numbers('AIOS ROWCHECK')))
        expected=[32]*4 if group<6 else [1,3,0,2]
        need([len(a[1]) for a in answers]==expected,'length')
        need([a[0] for a in answers]==([0]*4 if group<6 else [0,0,2,0]),'status')
        if group<6:
            need(group==0 or answers==results[0],'replay')
            need(answers[0][2]==(745301062,),'first trajectory')
            if group:
                timings.append(times)
        else:
            need(answers[0][1]==(61832,),'EOS')
        results.append(answers)
    need(list(lines)==['AIOS DONE'],'termination')
    return results,timings


def review(folder):
    gold=None
    single=[]
    batch=[]
    for tag in ('6a','9a','9b','6b'):
        batched=tag.startswith('9')
        answers,times=parse(folder/f'batch-{tag}.log',batched)
        if gold is None:
            gold=answers
        need(answers==gold,'IDs or row checksum changed')
        (batch if batched else single).extend(times)
    solo=[x[0] for x in single]
    a=list(map(sum,single))
    b=list(map(sum,batch))
    for label,values in [('serial first',solo),('serial total',a),('batch total',b)]:
        print(label,'us',values,'median',median(values))
    print('aggregate tokens/s',round(128e6/median(a),2),round(128e6/median(b),2),
          'speedup',round(median(a)/median(b),3),'first completion ratio',round(median(b)/median(solo),3))
    print('PASS 4 boots, 28 requests per boot including EOS, invalid ID, uneven lengths and checksums')

if __name__=='__main__':
    review(Path(sys.argv[1]))
