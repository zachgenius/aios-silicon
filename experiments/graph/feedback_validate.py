"""E346–347. Compare each ablation against an independent E340 audit."""
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_profile import PLAN,audit
from hybrid_replay import packet,check
from hybrid_validate import references,DISABLED

IMAGE = Path(Path("build/capture/feedback-cost").read_text().strip())
STOCK,_,RECORD,CACHED,NO_HEAD,NO_BODY,SCAN,SHAM,EMPTY = range(9)
MODES = [STOCK,CACHED,NO_HEAD,NO_BODY,SCAN,SHAM,EMPTY]


def row(mode,seq,k=17):
    return mode,seq[:6],k,64,DISABLED


def reject(cases,msg):
    raw = bytearray()
    for mode,ids,k,interval,eos in cases:
        b = packet(ids,k,interval,eos)
        raw.extend(b[:16]+struct.pack("<I",mode)+b[16:])
    p = subprocess.run([IMAGE/"audit"],input=raw,capture_output=True,cwd="/",timeout=90)
    check(p.returncode==1 and msg in p.stderr.decode(),"expected rejection "+msg)


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    print("control",sha256((PLAN/"audit").read_bytes()).hexdigest(),"probe",sha256((IMAGE/"audit").read_bytes()).hexdigest())
    a,b = references()
    lengths = [1,2,9,16,17]
    for seq,next_seq in [(a,b),(b,a)]:
        ctrl = audit([row(1,seq,k) for k in lengths])
        gold = {k:r[:2] for k,r in zip(lengths,ctrl,strict=True)}
        tests = [row(RECORD,next_seq),row(RECORD,seq)]+[row(m,seq,k) for k in lengths for m in MODES]
        results = audit(tests,IMAGE)
        check(results[0][1]==next_seq[6:23],"first capture")
        for r,(_,_,k,_,_) in zip(results[1:],tests[1:],strict=True):
            check(r[:2]==gold[k] and r[1]==seq[6:6+k],"different IDs, states or scores")
        print("prefix",seq[:6],"lengths",lengths,"matched all modes",MODES,"digest at 17",gold[17][0])
    for cases in [[row(CACHED,a)],[row(RECORD,b),row(NO_HEAD,a)],[row(RECORD,a,2),row(SCAN,a)]]:
        reject(cases,"uncaptured trajectory")
    for r in [row(RECORD,a,18),row(1,a),(STOCK,a[:6],2,1,DISABLED),(RECORD,a[:6],2,64,248044)]:
        reject([r],"diagnostic bounds")
    print("PASS 70 matched comparisons, two recaptures, seven invalid requests, all scanned blocks match CPU XOR")


if __name__=="__main__":
    main()
