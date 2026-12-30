"""E242 control. Price the uninstrumented first phase again at the same 4K extent."""
from grouped import (ENV, digest, folder, np, prompt, record, require,
                     snapshot, subprocess)
from tiles import bench, worker
from gap_graph import command, fingerprint

def main():
    snapshot()
    fingerprint()
    base = folder("long-candidate")
    require(digest((base/"window").read_bytes()) ==
            "034163e78b5e1a6fee28b847c95be8de6ed8b22a2cb698c499d0df986d199a56", "deployment")
    # Both requests use identical lengths. Keep the generated histories separate.
    ids = prompt(4096)
    alternate = [42,15,17,19] + ids[4:]
    require(len(alternate)==4096 and alternate!=ids, "held-out prefix")
    # Alternate prefixes so that cache leftovers would change the checked rows.
    wire = b"".join(record(x, 4) for x in (ids, alternate, ids))
    results = []
    # Grouped short-tail pipelines require interval one. Both inputs are
    # exactly 16 full tiles, so staged prefill uses the existing legacy tail.
    for group in (1,16):
        p = subprocess.run([base/"window","scores"], input=wire, capture_output=True,
                           env=dict(ENV, AIOS_PREFILL_GROUP=str(group), AIOS_TAIL="auto" if group==1 else "legacy"), timeout=90)
        require(not p.returncode, p.stderr.decode()[-400:])
        rows = np.frombuffer(p.stdout, "<f4").reshape(3,4,151936)
        require(np.isfinite(rows).all() and rows[0].tobytes()==rows[2].tobytes()
                and rows[0].tobytes()!=rows[1].tobytes(), "prefix isolation")
        print("group", group, "scores", digest(p.stdout))
        results.append(p.stdout)
    require(results[0]==results[1], "prefill submission drift")
    names = {"selected":worker(base), "staged":worker(base, tail="legacy", AIOS_PREFILL_GROUP="16"),
             "llama":command("default")}
    for data in (ids, alternate):
        t = bench(names, [data], 32, iterations=4, pause=.65, expected={"selected":17,"staged":2})
        def times(name):
            return np.array(t[4096,name])
        for name in ("selected","staged"):
            a = times(name)
            print(name,"non-GPU first median ms",round(np.median(a[:,0]-a[:,3]),4))
        for name in ("llama","staged"):
            delta = times("selected")-times(name)
            print("selected minus",name,"ms first decode wall",*np.median(delta[:,:3], axis=0).round(4),
                  "right wins",*(delta[:,:3]>0).sum(axis=0))
    snapshot()
    print("PASS submission grouping and current reference panel")

if __name__=="__main__":
    main()
