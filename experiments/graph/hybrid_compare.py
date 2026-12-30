"""E340. Matched, warm, interleaved timings of complete one-submission requests."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from statistics import median
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_replay import CASES, EXE, check, packet
from hybrid_validate import FAST, DISABLED, references


def ask(p,ids,gold):
    p.stdin.write(packet(ids,len(gold),64,DISABLED))
    p.stdin.flush()
    line = p.stdout.readline().split()
    check(len(line)==4+len(gold),"worker response")
    count,steps,ms,gpu,*tokens = line
    check(int(count)==1 and int(steps)==len(ids)+len(gold)-1,"one submission")
    check(list(map(int,tokens))==gold,"transcript changed")
    return float(ms),float(gpu)


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use python3 -I -S")
    refs = references()
    cases = [(5,8),(6,59),(32,1),(32,8),(64,1)]
    times = {c:[] for c in cases}
    with ExitStack() as stack:
        workers = []
        for exe in (EXE,FAST):
            print("host",exe.parent.parent.name,sha256(exe.read_bytes()).hexdigest())
            p = stack.enter_context(subprocess.Popen([exe],cwd="/",stdin=subprocess.PIPE,
                                                    stdout=subprocess.PIPE))
            workers.append(p)
            print("warmup",ask(p,refs[0][:6],refs[0][6:]))
        for rep in range(8):
            seq = refs[rep%2]
            for j,c in enumerate(cases if rep%2==0 else cases[::-1]):
                n,k = c
                ids,gold = CASES[rep%2] if n==5 else (seq[:n],seq[n:n+k])
                order = (0,1) if (rep//2+j)%2==0 else (1,0)
                results = {i:ask(workers[i],ids,gold) for i in order}
                times[c].append((results[0][0],results[1][0]))
                print("trial",rep,n,k,"first",order[0],"control wall/GPU",*results[0],
                      "planned wall/GPU",*results[1])
        for p in workers:
            p.stdin.close()
            check(p.wait(timeout=45)==0 and not p.stdout.read(),"worker completion")
    for (n,k),pairs in times.items():
        diffs = [a-b for a,b in pairs]
        print("prompt/output",n,k,"median ms",*map(median,zip(*pairs)),
              "median ratio",median(a/b for a,b in pairs),"paired gain ms",median(diffs),
              "range",min(diffs),max(diffs),"per interior",median(diffs)/(n-1))
    print("PASS 40 matched pairs, identical greedy IDs, two warmups excluded")


if __name__=="__main__":
    main()
