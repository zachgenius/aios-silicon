"""E343. Verify cache, logits, control flow and production transcripts."""
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_profile import PLAN,audit
from hybrid_replay import CASES,check,packet,run
from hybrid_validate import DISABLED,references
from tile_link import image


def expected_tiles(width,n,interval):
    i = tiles = 0
    while i<n-1:
        if i%2==0 and i+width<n and i%interval+width<=interval:
            tiles += 1
            i += width
        else:
            i += 1
    return tiles


def check_counts(p,width):
    ids,gold = CASES[0]
    # Include an odd submission boundary, a forced partial group,
    # the original one-position fallback and a full request.
    seq = ids+gold
    rows = [(seq[:10],3,interval,DISABLED) for interval in (1,3,5,8,64)]
    data = b"".join(packet(*r) for r in rows)
    q = subprocess.run([p/"generate"],cwd="/",input=data,capture_output=True,timeout=120)
    print(q.stderr.decode().strip())
    expected = sum(expected_tiles(width,len(tokens),interval) for tokens,_,interval,_ in rows)
    m = re.search(rb"executed_tiles=(\d+)",q.stderr)
    check(q.returncode==0 and m and int(m[1])==expected,"tile accounting")
    for line,(_,_,interval,_) in zip(q.stdout.splitlines(),rows,strict=True):
        n,pos,_,_,*out = line.split()
        check(int(pos)==12 and int(n)==(12+interval-1)//interval and list(map(int,out))==seq[10:],
              "odd submission boundary")
    for bad,msg in [(packet(seq,53),"request bounds"),(packet(ids,1,0),"request bounds"),
                    (packet([248320],1),"token out of range"),(packet(seq,2)[:-1],"truncated prompt"),
                    (packet(ids,1)+packet([7],64,1),"submission limit")]:
        q = subprocess.run([p/"generate"],cwd="/",input=bad,capture_output=True,timeout=60)
        check(q.returncode==1 and msg in q.stderr.decode(),"invalid input "+msg)


def main(stage="candidate",widths=(2,4)):
    check(sys.flags.isolated and sys.flags.no_site,"isolated Python required")
    seqs = references()
    lengths = (1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,30,31,32,33,34,60,61,62,63,64)
    prefixes = [(s[:n],1,64,DISABLED) for s in seqs for n in lengths]
    # E340's independently linked executable is the byte-level control.
    control = audit([(1,*r) for r in prefixes],PLAN)
    a,x = CASES[0]
    b,y = CASES[1]
    requests = [(a,8,64,x[0]),(b,8,64,y[2]),(a,8,64,248044),(b,8,64,248044)]
    requests += [(s[:n],65-n,64,DISABLED) for s in seqs for n in (6,15,16,17,31,32,33,61,62,63,64)]
    golds = [x[:1],y[:3],x,y]+[s[n:] for s in seqs for n in (6,15,16,17,31,32,33,61,62,63,64)]
    for width in widths:
        p = image(width,stage)
        print("checking",width,sha256((p/"generate").read_bytes()).hexdigest())
        got = audit([(1,*r) for r in prefixes],p)
        for (ids,*_),ref,out in zip(prefixes,control,got,strict=True):
            check(ref[:2]==out[:2],f"state/logit mismatch width {width} prefix {len(ids)}")
        print("bank and logits agreement",len(prefixes),"lengths",lengths,"last",got[-1][0])
        for out,gold in zip(run(requests,p/"generate"),golds,strict=True):
            check(out[0]==gold,"feedback transcript")
        check_counts(p,width)
        print("verified",width,"transcripts",len(golds),"intervals",5,"rejections",5)
    print("PASS paired digests, remainders, mixed submission intervals, resets, greedy IDs and forced EOS")


if __name__=="__main__":
    main()
