"""E344. Balanced warm requests against the unmodified E340 worker."""
from contextlib import ExitStack
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from statistics import median
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_compare import ask
from hybrid_replay import CASES,check
from hybrid_validate import FAST,references
from tile_link import image


def main(compact=False):
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    refs = references()
    cases = [(5,8),(6,59),(32,1),(32,8),(64,1)]
    times = {c:[] for c in cases}
    images = {1:FAST,4:image(4)/"generate","compact":image(4,"compact")/"generate"} if compact else {
        1:FAST,2:image(2)/"generate",4:image(4)/"generate"}
    orders = list(permutations(images))
    with ExitStack() as stack:
        workers = {}
        for w,exe in images.items():
            print("width",w,"host",sha256(exe.read_bytes()).hexdigest())
            p = stack.enter_context(subprocess.Popen([exe],cwd="/",stdin=subprocess.PIPE,stdout=subprocess.PIPE))
            workers[w] = p
            print("warmup",ask(p,refs[0][:32],refs[0][32:]))
        for rep in range(6):
            seq = refs[rep%2]
            for c in (cases if rep%2==0 else cases[::-1]):
                n,k = c
                ids,gold = CASES[rep%2] if n==5 else (seq[:n],seq[n:n+k])
                order = orders[(rep+cases.index(c))%len(orders)]
                results = {w:ask(workers[w],ids,gold) for w in order}
                times[c].append([results[w][0] for w in workers])
                print("trial",rep,n,k,"order",order,"wall/GPU ms",results)
        for p in workers.values():
            p.stdin.close()
            check(p.wait(timeout=45)==0 and not p.stdout.read(),"worker exit")
    for c,values in times.items():
        print("prompt/output",*c,"median wall ms",list(images),*map(median,zip(*values)))
        for j,w in enumerate(list(images)[1:],1):
            ratios = [row[0]/row[j] for row in values]
            print("width",w,"paired ratio median",median(ratios),"range",min(ratios),max(ratios))
        if compact:
            print("four rows divided by compact",median(row[1]/row[2] for row in values))
    print("PASS 30 matched triples, all outputs exact, three warmups excluded")


if __name__=="__main__":
    main()
