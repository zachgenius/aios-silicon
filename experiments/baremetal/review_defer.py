"""Rebuild E574 request order and compare guest decisions to native E573."""
import json,sys
from pathlib import Path
from statistics import mean
from compare import require
from screen_draft import load


def fixtures(root):
    _,final=load(root/'final.txt',final=True)
    _,held=load(root/'cases.txt')
    _,reuse=load(root/'reuse.txt',reuse=True)
    rows=(root/'final.txt').read_text().splitlines()
    rows+=(root/'cases.txt').read_text().splitlines()[-len(held):]
    rows+=(root/'reuse.txt').read_text().splitlines()
    require(len(rows)==len(final)+len(held)+len(reuse)==24,'prompt groups')
    for group in (rows,rows[::-1]):
        yield '4 5 4294967295 21 17 12 22\n'+'\n'.join(group)+'\n'


def parse(path,counters):
    lines=iter(path.read_text().splitlines())
    def numbers(tag):
        line=next(lines)
        require(line.startswith(tag+' '),tag)
        return tuple(map(int,line[len(tag)+1:].split()))
    result=[]
    for i in range(25):
        require(next(lines)=='AIOS INFER','start')
        us,=numbers('INFER_US')
        ids=numbers('AIOS IDS')
        checksum,=numbers('AIOS ROWCHECK')
        require(us>0 and len(ids)==(24 if i else 5) and all(0<=j<151936 for j in ids),'response')
        if counters is not None:
            stats=numbers('AIOS VERIFY')
            if i:
                expected=counters[i-1]
                require(stats==tuple(expected['hist']+[expected['matched']]),'native counters')
        result.append((us,ids,checksum))
    require(list(lines)==['AIOS DONE'],'session end')
    return result


def review(root,folder):
    expected=[]
    for name in ('final','confirm'):
        records=json.loads((root/(name+'.json')).read_text())
        require([r['policy'] for r in records]==['base','reuse','reuse','base'],'native order')
        expected.extend(records[1]['requests'])
    require(len(expected)==24,'native count')
    base,trial=[],[]
    reference=None
    for tag,fixture in zip('ab',fixtures(root),strict=True):
        require((folder/(tag+'.txt')).read_text()==fixture,'request order')
        for variant,samples in [('base',base),('defer',trial)]:
            counts=expected if tag=='a' else expected[::-1]
            rows=parse(folder/(variant+'-'+tag+'.log'),counts if variant=='defer' else None)
            if tag=='b':
                rows[1:]=rows[:0:-1]
            values=[r[1:] for r in rows]
            if reference is None:
                reference=values
            require(values==reference,'different IDs or final row checksums')
            samples.append([r[0] for r in rows[1:]])
    for label,indices in [('final',range(8)),('retest',range(8,24)),('all',range(24))]:
        a,b=([sum(row[i] for i in indices) for row in group] for group in (base,trial))
        wins=sum(sum(row[i] for row in trial)<sum(row[i] for row in base) for i in indices)
        print(label,'us',a,b,'means',mean(a),mean(b),'saving %',round(100*(1-mean(b)/mean(a)),2),
              'faster',wins,'of',len(indices))
    print('PASS 4 KVM boots, 100 responses including warmups, all IDs and row checksums, 48 measured proposal reports')


if __name__=='__main__':
    root,folder=map(Path,sys.argv[1:3])
    if sys.argv[3:]==['--prepare']:
        folder.mkdir(exist_ok=True)
        for tag,fixture in zip('ab',fixtures(root),strict=True):
            with (folder/(tag+'.txt')).open('x') as f:
                f.write(fixture)
    else:
        review(root,folder)
