"""Independent CPU fixture construction and strict comparisons against E497's frozen worker."""
from random import Random
import struct
import subprocess

from matching import require
from panel import packed,pack
from reason import worker


def check_program(original, candidate):
    rng = Random(95207)
    keys = [0,1,151935,42]
    constant = [3]*64
    fixed = [[constant]*4, [[n]*64 for n in range(4)],
             [constant[:n] for n in (64,1,32,33)],
             [[99]*30+[n//2,42,n] for n in range(4)]]
    cases = fixed[:]
    for n in (1,2,7,8,15,16,17,30,31,32,33,45,47,48,49,61,62,63,64):
        common = [rng.randrange(151936) for _ in range(n//3)]
        cases.append([common+[rng.randrange(151936) for _ in range(m-len(common))]
                      for m in (n,max(len(common),1),n,n-1 if n>1 else 1)])
    with worker([original]) as ref, worker(candidate) as test:
        for i,rows in enumerate(cases):
            target = packed(ref,rows,keys)
            require(packed(test,rows,keys)==target,"score mismatch "+str(i))
            reverse = packed(test,rows[::-1],keys[::-1],pad=151935)
            require(reverse == [z[::-1] for z in target[::-1]],"order or padding")
        require(packed(test,cases[0],keys)==packed(ref,cases[0],keys),"ABA")
    raw = pack(cases[0],keys)
    for offset,value in [(0,0),(4,65),(20,151936),(32,151936)]:
        bad = raw[:offset]+struct.pack("<I",value)+raw[offset+4:]
        run = subprocess.run(candidate,input=bad,capture_output=True,timeout=30)
        require(run.returncode == 1 and not run.stdout and
                run.stderr.splitlines()[-1] in (b"option",b"input",b"length"),"malformed acceptance")
    print("PASS",len(cases),"cases, all scores exact both orders, 4 malformed, padding and replay")
