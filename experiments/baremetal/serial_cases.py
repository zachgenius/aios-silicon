"""Construct the E566 serial session or verify its results against local source fixtures."""
import argparse
from pathlib import Path
import re
import struct
from compare import ABI,require


def fixture(path,edge=False):
    req=ABI.unpack(path.with_suffix('.req').read_bytes())
    line=' '.join(map(str,req[:3]+req[5:5+req[0]]))
    if edge:
        result=path.with_suffix('.out').read_bytes()
        ids=ABI.unpack_from(result)[517:]
    else:
        result=path.with_suffix('.ref').read_bytes()
        ids=struct.unpack_from(f'<{req[1]}I',result)
    return line,'AIOS IDS '+' '.join(map(str,ids))


def corpus(root,edge):
    cases=[fixture(root/str(i)) for i in range(9)]
    first=cases[1]
    yield first
    yield '2 1 4294967295 0','AIOS REJECT framing'
    yield '1 1 4294967295 151936','AIOS REJECT 2'
    yield '1 65 4294967295 0','AIOS REJECT 1'
    yield '1 1 4294967296 0','AIOS REJECT framing'
    values=first[0].split()
    values[2]=first[1].split()[2]
    yield ' '.join(values),'AIOS IDS '+values[2]
    yield from cases
    yield fixture(edge,True)
    yield first


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('cases',type=Path)
    cli.add_argument('edge',type=Path)
    cli.add_argument('--review',type=Path)
    args=cli.parse_args()
    rows=list(corpus(args.cases,args.edge))
    if not args.review:
        for line,_ in rows:
            print(line)
        return
    log=args.review.read_text()
    results=re.findall(r'^AIOS (?:IDS|REJECT) .+$',log,re.M)
    require(results==[answer for _,answer in rows] and log.rstrip().endswith('AIOS DONE'),'responses')
    checks=re.findall(r'^AIOS ROWCHECK (\d+)$',log,re.M)
    require(len(checks)==len(rows)-4 and checks[0]==checks[-1]==checks[3]=='2122259679','isolation')
    print('PASS',len(rows),'requests including 4 rejections, EOS, 512-position boundary and replay')


if __name__=='__main__':
    main()
