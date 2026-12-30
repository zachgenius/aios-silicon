"""E339. Compare both private banks and full final scores, then test the shipping ABI."""
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_replay import CASES, EXE, check, link, packet, run
from hybrid_profile import PLAN, audit
from hybrid_long import GOLD

FAST = PLAN/"generate"
DISABLED = 0xffffffff


def references():
    # Reuse E336's cold-verified transcripts as teacher-forced prefixes.
    rows = [(ids,59,64,DISABLED) for ids,_ in GOLD]
    ref = []
    for ((ids,h),(tokens,_,_)) in zip(GOLD,run(rows),strict=True):
        check(sha256(struct.pack("<59I",*tokens)).hexdigest()==h,"E336 holdout")
        ref.append(ids+tokens)
    return ref


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use python3 -I -S")
    ref = references()
    # Verify every early boundary and both parities near capacity. The
    # final full step leaves the preceding prompt state in the other bank.
    lengths = [1,2,3,4,5,6,7,8,15,16,31,32,33,63,64]
    requests = [(seq[:n],1,64,DISABLED) for seq in ref for n in lengths]
    # Within the original six-token prompt the next supplied token is
    # unconstrained. Ask the intact E336 generator for its actual argmax.
    early = iter(run([r for r in requests if len(r[0])<6]))
    results = iter(audit([(m,*r) for r in requests for m in (0,1)]))
    for seq in ref:
        for n in lengths:
            a,b = next(results),next(results)
            expected = [seq[n]] if n>=6 else next(early)[0]
            check(a[:2]==b[:2] and a[1]==expected,f"prefix state or logits at {n}")
        print("verified both banks, logits and ID",lengths,"last digest",a[0])
    link(PLAN,scheduled=True)
    (a,x),(b,y) = CASES
    rows = [(a,8,64,248044),(b,8,1,248044),(a,8,3,x[1]),(b,8,64,y[0]),
            (b,8,64,248044),(a,8,1,248044),(a,8,64,248044)]
    golds = [x,y,x[:2],y[:1],y,x,x]
    for seq in ref:
        for n in [6,31,32,63,64]:
            rows.append((seq[:n],65-n,64,DISABLED))
            golds.append(seq[n:])
    for (out,_,_),gold in zip(run(rows,FAST),golds,strict=True):
        check(out==gold,"feedback or EOS")
    for bad,msg in [(packet(a,61),"request bounds"),(packet(a,2,0),"request bounds"),
                    (packet([248320],1),"token out of range"),(packet(a,2)[:-1],"truncated prompt"),
                    (packet(a,1)+packet([7],64,1),"submission limit")]:
        p = subprocess.run([FAST],cwd="/",input=bad,capture_output=True,timeout=90)
        check(p.returncode==1 and msg in p.stderr.decode(),"bad input "+msg)
    print("PASS 30 paired state/logit digests, 17 transcripts, forced EOS, resets and five rejections")
    print("E336",sha256(EXE.read_bytes()).hexdigest(),"planned",sha256(FAST.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
