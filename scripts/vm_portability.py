"""New workload test. Only the request generator and oracle know the problem."""
from itertools import product, permutations
import sys
from vm_study import BUILD, VM, check, digest, fingerprint, invoke


def valid_boards():
    rows = range(4)
    return [b for b in permutations(range(1,5))
            if len({b[i]+i for i in rows}) == len({b[i]-i for i in rows}) == 4]


def test():
    fingerprint()
    image = BUILD/"queens.rvm"
    print("queens",digest(image))
    jobs = list(product(range(5),repeat=4))
    jobs.extend([(5,0,0,0),(0,0,0,4294967295),(0,0,0,0)])
    boards = valid_boards()
    check(len(boards)==2, "permutation oracle")
    results = invoke(image, ["0 "+" ".join(map(str, pins)) for pins in jobs], log=True)
    counts = [0,0,0]
    for i,(pins,row) in enumerate(zip(jobs,results)):
        expected = [int("".join(map(str,b))) for b in boards if all(p in (0,v) for p,v in zip(pins,b))]
        check(int(row[2])==1 and row[6:8]==["0","0"] and
              list(map(int,row[8:]))==[len(expected), *expected], f"incorrect placement for {pins}")
        if i<625:
            counts[len(expected)]+=1
    check(results[0][2:]==results[-1][2:], "request isolation")
    print("free",",".join(results[0]))
    print("E44 PASS inputs=625 invalid=2 repeat=1 counts",counts,
          "max_steps",max(int(row[3]) for row in results),"max_depth",max(int(row[4]) for row in results))


if __name__=="__main__":
    test()
