"""Independent reference tasks, disjoint demonstrations and evaluation inputs."""
from random import Random
from statistics import median
from time import perf_counter_ns

from synthesis import check, explicit, learn


def rows(seed):
    r = Random(seed)
    v = [r.randint(-10, 10) for _ in range(r.randint(3, 9))]
    w = [r.randint(-6, 6) for _ in v]
    a, b, c = [r.randint(-19, 19) for _ in range(3)]
    s = " " * r.randint(0, 3) + "".join(r.choices("aBcD -x", k=10)) + "  "
    return [
        ("balance", dict(a=a,b=b,c=c), a*b+c),
        ("distance", dict(a=a,b=b), max(a,b)-min(a,b)),
        ("distinct", dict(v=v), len(set(v))),
        ("invoice", dict(v=v,w=w), sum(x*y for x,y in zip(v,w))),
        ("sorted_set", dict(v=v), sorted(set(v))),
        ("descending", dict(v=v), sorted(v,reverse=True)),
        ("threshold", dict(v=v,a=a//3), sum(x for x in v if x>a//3)),
        ("shifted", dict(v=v,a=a), [x+a for x in v]),
        ("normalize", dict(s=s), s.strip().lower()),
        ("reverse_caps", dict(s=s), "".join(reversed(s)).upper()),
        ("inner_size", dict(s=s), len(s.strip())),
        ("label", dict(s=s,t=str(b)), s.strip()+str(b)),
    ]


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("accepted invalid request")


def negative():
    ex = [{"x":{"a":1}, "y":1}]
    check(learn(ex).execute({"a":-3})["status"] == "ambiguous", "conflict")
    check(learn(ex+[dict(x={"a":1},y=2)]).execute({"a":1})["status"] == "no_match", "impossible")
    reject(lambda: learn(ex,limit=1))
    reject(lambda: learn(ex*17))
    reject(lambda: learn(ex).execute({"a":True}))
    reject(lambda: learn(ex).execute({"b":1}))
    v = {"v":[9,2,1]}
    p = explicit(["sub",["max","v"],["min","v"]], v)
    check(p.execute(v)["value"] == 8 and p.execute({"v":[]})["status"] == "undefined", "bounds")
    reject(lambda: p.execute({"v":[1]*65}))
    reject(lambda: explicit(["sum","a"], {"a":4}))
    reject(lambda: explicit(["unknown","a"], {"a":4}))
    check(explicit(["mul","a","a"], {"a":1}).execute({"a":10**9})["status"] == "undefined", "overflow")
    print("PASS conflicts, impossible, budget, type, names, lengths, undefined, overflow")


def run():
    negative()
    train, test = [rows(i) for i in range(10)], [rows(i) for i in range(1000,1100)]
    for order in (0,1):
        for optimized in ([False,True] if not order else [True,False]):
            times, solves, correct, abstain, by20 = [], [], 0, 0, 0
            for i, (name,_,_) in enumerate(train[0]):
                demos = [dict(x=row[i][1],y=row[i][2]) for row in train]
                other = learn(demos, not optimized)
                start = perf_counter_ns()
                p = learn(demos, optimized)
                times.append((perf_counter_ns()-start)/1e6)
                check(p.trees == other.trees and p.tested == other.tested and p.trees, name)
                print(name,"tested",p.tested,"survivors",len(p.trees),"first",p.trees[0])
                for case in test:
                    _, row, expected = case[i]
                    check(all(row != d["x"] for d in demos), "train collision")
                    ref = other.execute(row, not optimized)
                    start = perf_counter_ns()
                    out = p.execute(row, optimized)
                    solves.append((perf_counter_ns()-start)/1e6)
                    check(out == ref, name)
                    if out["status"] == "ok":
                        check(out["value"] == expected, name)
                        correct += 1
                        by20 += solves[-1]<=20
                    else:
                        abstain += 1
            print("summary",order,"tape",optimized,"correct",correct,"abstain",abstain,"by20",by20,
                  "compile_ms",median(times),"max_ms",max(times),"solve_us",median(solves)*1000)


if __name__ == "__main__":
    run()
