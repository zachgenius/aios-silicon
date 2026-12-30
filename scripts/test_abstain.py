"""Apply three answer policies to the same 32 independently checked VM traces."""
from collections import Counter
from choose import decision
from vm_choices import VM,Job,overlap,route,run,vocabulary,digest,check
from test_vm_choose import call


def main():
    source=VM/"fixtures/abstain.tsv"
    print("fixture",digest(source))
    rows=[s.split("\t") for s in source.read_text().splitlines()]
    vocab=vocabulary()
    cases=[]
    for start in (0,4):
        kit=rows[start:start+4]
        ids=tuple(vocab["Ġ"+item[0]] for item in kit)
        desc=[item[1] for item in kit]
        for style in (2,3):
            for cap in (7,4):
                for i in range(4):
                    j=(i+1)%4
                    clues=(kit[i][style],kit[j][style])
                    prior=overlap(clues[0],desc)+overlap(clues[1],desc)
                    job=Job(ids,(1,2,3,4),cap,tuple("To "+c+", I would use a" for c in clues),
                            prior,route(prior))
                    cases.append((job,clues,4*i+j,style))
    results=run([x[0] for x in cases])
    counts={name:Counter() for name in ("never","price","evidence")}
    wrong_unique=0
    for i,((job,clues,gold,style),row) in enumerate(zip(cases,results)):
        attempts=job.verify(row)
        if style==3 and job.allowance==0 and attempts[0]!=gold:
            wrong_unique+=1
        verdict=[]
        for policy,totals in counts.items():
            answer,status=decision(policy,clues,job.prior,attempts)
            if answer is None:
                key="lost" if job.allowed(gold) else "necessary"
            else:
                check(job.allowed(answer),"invalid assignment")
                key="correct" if answer==gold else "wrong"
            totals[key]+=1
            verdict.append(status)
        print(i,style,job.cap,gold,job.allowance,attempts,*verdict)
    for key,totals in counts.items():
        print(key,dict(totals))
        check(sum(totals.values())==32,"missing cases")
    check(counts["evidence"]["wrong"]==0 and wrong_unique>0,"guard missed a contrast")
    check(decision("evidence",("a","b"),(0,)*8,[1])==(None,"abstain_evidence"),"tie")
    check(decision("evidence",("a","b"),(0,)*8,[1,16])==(None,"no_feasible_pair"),"exhaustion")
    for clues,cap,status in [(("tell time","cool room"),5,"abstain_price"),
                             (("tell time instead of sleep","light desk"),7,"abstain_exclusion")]:
        result=call(*clues,"--cap",str(cap),"--abstain","evidence")
        check(result["answer"] is None and result["cost"] is None and result["status"]==status,"CLI")
    print("E55 PASS wrong_unique_in_contrasts",wrong_unique)


if __name__=="__main__":
    main()
