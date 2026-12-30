"""Replay one fixed prompt across multicore boot captures."""
from pathlib import Path
import re,sys
from statistics import median
from hardware import need


def review(directory):
    for kind in ('base','direct'):
        root=directory/kind
        logs=(root/'series.log').read_text()
        expected=[1,2,4,4,1,2,2,4,1]
        if kind=='direct':
            logs+=(root/'extra.log').read_text()
            expected+=[8,8,8,4]
        samples=re.findall(r'^([1248]-[abcd]) ([1248]) KVM PASS ([0-9.]+) ms$',logs,re.M)
        need([int(n) for _,n,_ in samples]==expected and
             len({s[0] for s in samples})==len(expected),'rotation')
        times={}
        for tag,cores,t in samples:
            data=(root/(tag+'.uart')).read_bytes()
            need(b'AIOS EXIT_OK' in data and data.count(b'AIOS DONE')==1 and
                 b'AIOS ERROR' not in data,'handoff')
            jobs=0 if cores=='1' else 1970
            expected_frame=(f'AIOS TEAM {cores}\r\nAIOS INFER\r\nAIOS IDS 21718 13 576 6722 315 9625\r\n'
                            f'AIOS JOBS {jobs}\r\nAIOS ROWCHECK 2122259679\r\n\r\nAIOS DONE')
            need(expected_frame.encode() in data and tag[0]==cores and 0<float(t)<45000,'response')
            if tag=='4-d':
                print('four-core confirmation ms',t)
            else:
                times.setdefault(cores,[]).append(float(t))
        for n,values in times.items():
            print(kind,n,'KVM PASS',values,'median ms',median(values))

if __name__=='__main__':
    review(Path(sys.argv[1]))
