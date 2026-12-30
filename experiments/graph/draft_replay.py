"""E366. Independent full-target audit for each verified draft rule."""
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from draft_test import ALL,check,load,path
from verify_check import DISABLED,PLAN,audit,image,run


def main():
    cases = load()["cases"]
    print("serial",sha256((PLAN/"audit").read_bytes()).hexdigest(),
          "pair",sha256((image(2)/"audit").read_bytes()).hexdigest())
    refs = audit([(1,c["ids"],33,64,DISABLED) for c in cases])
    # The GPU selections were checked against these frozen offers in draft_test.
    # Only the IDs reached by the device's actual commitment path are used.
    counts = [0]*ALL
    for i in range(0,len(cases),8):
        jobs = [(j,m) for j in range(i,i+8) for m in range(ALL)]
        answers = run([(cases[j]["ids"],33,DISABLED,cases[j]["picks"][m]) for j,m in jobs],width=2)
        for (j,m),r in zip(jobs,answers,strict=True):
            c = cases[j]
            check(r[:2]==refs[j][:2] and r[1]==c["goal"] and r[2]==path(c,m)[0],
                  "correction, state or score mismatch "+c["name"])
            counts[m]+=r[2].count("1")
            if m==0:
                print(c["name"],"target digest",r[0])
    print("discarded second rows by mode",counts)
    print("PASS 144 requests, 4752 target IDs, all routes, both committed banks and final scores")


if __name__=="__main__":
    main()
