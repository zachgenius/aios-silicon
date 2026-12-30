"""Both policies draft. This tests the cost of varying verification width."""
from bench import PROMPTS, Text, check, idle_required, load_snapshot, splash, sha256
import os, json
from statistics import median

tok=Text()
ids=[tok.encode(s) for s in PROMPTS]
print("raw",ids)
for mode in ("auto","all"):
    idle_required()
    load_snapshot()
    print("policy",mode)
    with splash(os.environ["Q4_MODEL"],os.environ["Q4_DRAFT"],mode) as run:
        rows=[]
        for t in range(-1,3):
            for j in range(3):
                idle_required()
                i=(j+max(0,t))%3
                row=run(ids[i])
                idle_required()
                check(row["n"]==32 and row["after"]==31 and row["cycles"]>0,"draft counters")
                row.update(trial=t,prompt=i,digest=sha256(row.pop("text").encode()).hexdigest())
                if t>=0:
                    rows.append(row)
                    print("policy_row",json.dumps(row))
        print(mode,"decode/client",*[round(median(n/r[k] for r in rows),3)
              for k,n in (("decode",31000),("wall",32000))],"cycles/accepted/draft",
              *[sum(r[k] for r in rows) for k in ("cycles","accepted","draft")])
    load_snapshot()
