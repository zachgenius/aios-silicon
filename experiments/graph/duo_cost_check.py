"""E365. Check exact paired projection replay including rejected and terminal rows."""
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_check import DISABLED,audit,case,check,decode,references,wire

ROOT = Path(Path("build/capture/pair-cost").read_text().strip())
EXE = ROOT/"audit"
SERIAL,STOCK,CAPTURE,CHECK,MATRICES,CACHED = range(6)


def request(mode,case):
    ids,k,eos,offers = case
    body = wire(ids,k,eos,None if mode==SERIAL else offers)
    return body[:16]+struct.pack("<I",mode)+body[20:]


def run(batch,error=None):
    check(0<len(batch)<=64,"batch")
    p = subprocess.run([EXE],cwd="/",input=b"".join(request(*r) for r in batch),
                       capture_output=True,timeout=240)
    if error:
        check(p.returncode==1 and error in p.stderr.decode(),"expected "+error)
        return
    print(p.stderr.decode().strip())
    check(p.returncode==0,"probe execution")
    rows = [(x,k,eos,None if m==SERIAL else offers) for m,(x,k,eos,offers) in batch]
    return decode(p.stdout,rows,2)


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    print("probe",sha256(EXE.read_bytes()).hexdigest())
    a,b = references()
    tests = []
    for seq in (a,b):
        tests.extend(case(seq,6,k) for k in (3,5,9,17))
        tests.extend(case(seq,7,17,bad) for bad in ((),range(1,17,3),range(1,17)))
        tests.extend([case(seq,6,17,range(1,17,3)),case(seq,6,17,range(1,17)),
                      case(seq,6,4,[1]),case(seq,7,6),case(seq,48,17)])
    for parity in (0,1):
        n,seq = next((j,s) for j in range(6+parity,54,2) for s in (a,b) if len(set(s[j:j+4]))==4)
        tests.extend(case(seq,n,9,eos=seq[n+j]) for j in (0,1,2))
        tests.append(case(seq,n,9,[1],seq[n+1]))
    gold = audit([(1,x,k,64,eos) for x,k,eos,_ in tests])
    modes = (STOCK,CAPTURE,CHECK,MATRICES,CACHED)
    groups = 0
    for start in range(0,len(tests),12):
        chunk = tests[start:start+12]
        it = iter(run([(m,t) for t in chunk for m in modes]))
        for j,t in enumerate(chunk,start):
            answers = [next(it) for _ in modes]
            check(all(r[:2]==gold[j][:2] and r[2]==answers[0][2] for r in answers),"boundary "+str(j))
            route = answers[0][2]
            groups += route.count("1")+route.count("2")
            print("prompt",len(t[0]),"outputs",len(answers[0][1]),"path",route,"digest",answers[0][0])
    sample = case(a,6,9)
    run([(MATRICES,sample)],"uncaptured trajectory")
    for altered in (case(b,6,9),case(a,6,8),case(a,6,9,[1]),case(a,6,9,eos=a[7])):
        run([(CAPTURE,sample),(CHECK,altered)],"uncaptured trajectory")
    run([(CAPTURE,case(a,6,18))],"probe length")
    print("PASS",groups,"groups",groups*2*187,"projected rows",len(tests)*len(modes),
          "matched requests and six capture guards")


if __name__=="__main__":
    main()
