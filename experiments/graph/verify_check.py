"""E351. Compare every commitment boundary with an independent E340 audit."""
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_profile import PLAN,audit
from hybrid_replay import check,link,packet
from hybrid_validate import DISABLED,references

def image(width):
    name = {2:"verify-two",4:"verify-four"}[width]
    return Path((Path("build/capture")/name).read_text().strip())


ROOT = image(4) if Path("build/capture/verify-four").exists() else None
EXE = ROOT/"audit" if ROOT else None


def wire(ids,k,eos,offers):
    raw = packet(ids,k,64,eos)
    if offers=="suffix":
        return raw[:16]+struct.pack("<I",2)+raw[16:]
    extra = b"" if offers is None else struct.pack(f"<{k-1}I",*offers)
    return raw[:16]+struct.pack("<I",int(offers is not None))+raw[16:]+extra


def predict(prefix):
    # Independent history search. Descending end positions break ties
    # in favor of the nearest match, with periodic wrap for short spans.
    for size in range(len(prefix)-1,0,-1):
        for end in range(len(prefix)-1,size-1,-1):
            if prefix[end-size:end]==prefix[-size:]:
                return (prefix[end:]*3)[:3]
    return prefix[-1:]*3


def path(ids,out,k,offers,issued,width=4):
    # Output zero came from the last prompt row. The first prediction
    # that differs from the proposal is itself a valid committed token.
    j = 1
    parts = []
    while j<len(out):
        if offers is None or k-j<width:
            j += 1
            parts.append("s")
            continue
        start = j
        if offers=="suffix":
            guesses = predict(ids+out[:start])[:width-1]
            check(guesses==issued[:width-1],"causal offer")
            del issued[:width-1]
        else:
            guesses = offers[start-1:start+width-2]
        while j<len(out) and j-start<width:
            j += 1
            if j-start==width or out[j-1]!=guesses[j-start-1]:
                break
        parts.append(str(j-start))
    check(not issued,"unused causal offers")
    return "".join(parts) or "-"


def run(rows,*,width=4):
    exe = image(width)/"audit"
    check(0<len(rows)<=64,"jobs")
    p = subprocess.run([exe],input=b"".join(wire(*r) for r in rows),capture_output=True,cwd="/",timeout=240)
    print(p.stderr.decode().strip())
    check(p.returncode==0,"verification worker")
    return decode(p.stdout,rows,width)


def decode(stdout,rows,width):
    results = []
    for raw,(ids,k,eos,offers) in zip(stdout.decode().splitlines(),rows,strict=True):
        order,*fields = raw.split()
        issued = []
        if offers=="suffix":
            label,*values = fields.pop(0).split(",")
            check(label=="offers","causal record")
            issued = list(map(int,values))
        digest,count,seen,ms,gpu,*tokens = fields
        out = list(map(int,tokens))
        check(0<len(out)<=k and (len(out)==k or out[-1]==eos) and eos not in out[:-1],"stop")
        check(int(count)==1 and int(seen)==len(ids)+len(out)-1 and len(digest)==64,"cursor")
        check(path(ids,out,k,offers,issued,width)==order,"wrong commitment path "+order)
        check(float(gpu)>0 and float(ms)>0,"duration")
        results.append((digest,out,order,float(gpu),float(ms)))
    return results


def case(seq,n,k,wrong=(),eos=DISABLED):
    guess = seq[n+1:n+k]
    for j in wrong:
        guess[j-1] = (guess[j-1]+1)%248320
    return seq[:n],k,eos,guess


def main(width=4):
    root = image(width)
    exe = root/"audit"
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    link(root,scheduled=True,audit=True,tile=True)
    print("control",sha256((PLAN/"audit").read_bytes()).hexdigest())
    a,b = references()
    rows = []
    for seq in (a,b):
        for n in (6,7):
            rows += [case(seq,n,k) for k in (1,2,3,4,5,6,7,8,9,17)]
            rows += [case(seq,n,12,[j]) for j in (1,2,3)]
            rows += [case(seq,n,13,range(1,13))]
        rows += [case(seq,6,59),case(seq,7,58),case(seq,60,5),case(seq,64,1)]
    # Stop after each possible first-group row to expose its full logits
    # and both states. Also check EOS on the first selection and correction.
    for parity in (0,1):
        n,seq = next((j,s) for j in range(6+parity,56,2) for s in (a,b) if len(set(s[j:j+5]))==5)
        rows += [case(seq,n,9,eos=seq[n+j]) for j in range(5)]
        rows += [case(seq,n,9,[j],seq[n+j]) for j in (1,2,3)]
    rows.extend([(a[:6],17,DISABLED,None),(b[:6],17,DISABLED,None)])
    rows += [(seq[:n],k,eos,"suffix") for seq in (a,b) for n,k,eos in
             [(6,59,DISABLED),(7,58,DISABLED),(6,9,seq[7]),(6,5,seq[6]),(64,1,DISABLED)]]
    for start in range(0,len(rows),48):
        batch = rows[start:start+48]
        gold = audit([(1,ids,k,64,eos) for ids,k,eos,_ in batch])
        for r,g,req in zip(run(batch,width=width),gold,batch,strict=True):
            check(r[:2]==g[:2],"state, ID or logit mismatch "+str((len(req[0]),req[1],r[2])))
            print("length",len(req[0]),"outputs",len(r[1]),"path",r[2],"digest",r[0])
    good = wire(*case(a,6,5))
    for bad,reason in [(good[:-1],"truncated offers"),(good[:-4]+struct.pack("<I",248320),"offer out of range"),
                       (struct.pack("<I",1)+good[4:],"verification interval"),
                       (good[:16]+struct.pack("<I",3)+good[20:],"profile variant"),
                       (good[:8]+struct.pack("<I",60)+good[12:],"request bounds")]:
        p = subprocess.run([exe],input=bad,capture_output=True,cwd="/",timeout=60)
        check(p.returncode==1 and reason in p.stderr.decode(),"expected "+reason)
    print("PASS",len(rows),"matched states, scores, paths and tokens, five invalid requests")


if __name__=="__main__":
    main()
