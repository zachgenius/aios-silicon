"""Recount the fixed E521 comparisons. Ratios use paired requests, not ratios of medians."""
import ast
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def read(label):
    path = Path(__file__).resolve().parents[2]/"results"/("2026-12-27-e521-"+label+".txt")
    rows = defaultdict(list)
    fixtures = {}
    lines = path.read_text().splitlines()
    assert lines[2]=="Clean working tree" and lines[-1]=="Suite exit=0"
    for line in lines:
        if line.startswith("fixture "):
            _,case,sha,outputs = line.split(" ",3)
            native,external = outputs.removeprefix("native ").split(" llama ")
            a,b = json.loads(native),json.loads(external)
            assert len(a)==len(b)==32
            fixtures[case] = (sha,a,b)
        if line.startswith("trial "):
            _,rep,case,n,k,tail = line.split(" ",5)
            body,raw = tail.split(" agreement ")
            t = json.loads(body)
            hits = ast.literal_eval(raw)
            assert set(t)==set(hits)=={"original","old_single","split","new_single","llama"}
            assert all(x==32 for name,x in hits.items() if name!="llama")
            assert k=="32" and case=="fresh"+n and int(rep)==len(rows[int(n)])
            rows[int(n)].append((t,hits["llama"]))
    assert set(rows)=={32,128,512,4096} and len(fixtures)==4
    for n,values in rows.items():
        _,a,b = fixtures["fresh"+str(n)]
        assert len(values)==2 and all(hits==sum(x==y for x,y in zip(a,b)) for _,hits in values)
    return rows,fixtures


def main():
    a,fixtures = read("fresh")
    b,replay = read("repeat")
    assert fixtures==replay
    for n in sorted(a):
        rows = [t for t,_ in a[n]+b[n]]
        print("input",n,"external matches/32",a[n][0][1])
        for key in ("original","split","old_single","new_single","llama"):
            medians = [round(median(t[key][j] for t in rows),3) for j in range(3)]
            print(key,"wall and split ms",medians if "single" not in key else medians[:1])
        for new,base,j in (("new_single","old_single",0),("new_single","llama",0),
                           ("split","original",1),("split","original",2)):
            ratios = [t[new][j]/t[base][j] for t in rows]
            print(new,base,j,"median ratio",round(median(ratios),4),"wins",sum(r<1 for r in ratios),
                  "orders",[round(median(ratios[i::2]),4) for i in (0,1)])
    print("PASS two traces, identical native trajectories, matching fixtures and control recount")


if __name__=="__main__":
    main()
