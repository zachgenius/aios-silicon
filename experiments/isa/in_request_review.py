"""E242. Check whether one sweep of seven different bands closes the time budget."""
from pathlib import Path
from statistics import mean, median
from hashlib import sha256

def check(v, why):
    if not v:
        raise ValueError(why)


def review(path):
    log = path.read_text()
    check(log.rstrip().endswith("Suite exit=0") and "Clean working tree" in log, "source")
    print("bands", sha256(path.read_bytes()).hexdigest())
    base = []
    data = {}
    for line in log.splitlines():
        if line.startswith("request "):
            _, j, name, first, gpu, *_ = line.split()
            if name == "base":
                check(int(j) == len(base), "order")
                base.append(float(gpu))
        if line.startswith("regions "):
            _, mode, j, *values = line.split()
            rows = data.setdefault(mode, [])
            check(len(values)==12 and int(j)==len(rows), "row")
            rows.append(list(map(float, values)))
    check(len(base)==7 and all(len(data[m])==7 for m in ("band","block","detail","attention")), "coverage")
    print("base mean median min max GPU ms", mean(base), median(base), min(base), max(base))
    # Each intact group is observed on one request. The sweep includes all
    # seven requests, so compare the sum to the mean of their seven controls.
    intact = sum(row[9] for row in data["block"])+mean(row[7] for row in data["block"])
    print("intact reconstruction", intact, "over mean base", intact/mean(base))
    for name in ("band", "detail"):
        check("attribution "+name+" eligible" in log, "perturbed")
        rows = data[name]
        # Index order after the region ID is passes, GPU, span, covered,
        # projection, attention, residual, head, unsampled, intact, pack, merge.
        sums = list(map(sum, zip(*rows)))
        p, a, r, h = sums[4]+sums[10], sums[5]+sums[11], sums[6], sums[7]/7
        total = p+a+r+h
        print(name, "projection attention other head ms", p,a,r,h,
              "shares", *[round(x/total,5) for x in (p,a,r,h)])
        print(name, "sweep minus mean control ms", total-mean(base),
              "relative to intact",total/intact)
        # Give each measured band the same reference clock by scaling by
        # covered time for that request. Estimate sensitivity, never a speed.
        shares = [sum((row[i]+(row[i+6] if i in (4,5) else 0))/row[3] for row in rows)
                  for i in (4,5,6)]
        shares.append(mean(row[7]/row[3] for row in rows))
        print(name,"sum of within-request shares projection attention other head and closure",
              *[round(v,6) for v in shares],round(sum(shares),6))
        print(name, "excess over E241 projection attention controls ms", round(p-404.0323,4),round(a-348.4366,4))
    shares = [row[5]/row[3] for row in data["attention"]]
    print("independent attention share min median max", min(shares),median(shares),max(shares))
    print("PASS reviewed in-request sweep")

if __name__=="__main__":
    review(Path("results/2026-12-24-e242-bands.txt"))
