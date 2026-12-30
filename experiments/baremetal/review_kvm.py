"""Offline review of the E562 serial captures. No VM-management access required."""
import hashlib
from pathlib import Path
import re
from statistics import median
import struct
import sys
import tomllib

from hardware import need, select, uart


def review(directory, reference):
    profile=tomllib.loads(uart(directory/'probe.uart',3072))
    need(select(profile)=='avx2' and profile['gpu'][0]['access']=='unavailable','profile')
    print('probe',profile)
    raw=reference.read_bytes()
    need(len(raw)==6*4+151936*4,'Qwen3 case 1 FP32 reference')
    expected=list(struct.unpack_from('<6I',raw))
    print('reference sha256',hashlib.sha256(raw).hexdigest(),'IDs',expected)
    summary=(directory/'paired.log').read_text()
    rows=re.findall(r'^(sse2|avx2)-(\d+) KVM PASS ([0-9.]+) ms$',summary,re.M)
    order=['sse2','avx2','avx2','sse2','avx2','sse2','sse2','avx2']
    need([r[0] for r in rows]==order and summary.strip().endswith('status: stopped'),'boot order')
    values={'sse2':[],'avx2':[]}
    for arch,i,ms in rows:
        need(int(i)==len(values[arch])+1 and 0<float(ms)<45000,'sample')
        values[arch].append(float(ms))
    for arch,times in values.items():
        for suffix in ('','-1','-2','-3','-4'):
            log=(directory/(arch+suffix+'.uart')).read_bytes()
            frame=re.search(rb'AIOS LOADER\r\nAIOS EXIT_OK\r\nAIOS CPU ([a-z0-9 ]+)\r\n'
                            rb'AIOS INFER\r\nAIOS IDS([ 0-9]+)\r\nAIOS DONE',log)
            need(frame and log.count(b'AIOS IDS')==1 and b'AIOS ERROR' not in log,'guest completion')
            need(frame[1].decode().split()==profile['features'],'CPU state')
            need(list(map(int,frame[2].split()))==expected,'source disagreement')
        print(arch,'PASS 5 boots, 6 choices each. Timed samples ms',times,'median',median(times))
    print('wide faster in',sum(a<b for a,b in zip(values['avx2'],values['sse2'])),'of 4 pairs')


if __name__=='__main__':
    review(*map(Path,sys.argv[1:]))
