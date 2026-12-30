"""E352. Matched one-command feedback with perfect and corrupted offers."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_check import image,DISABLED,case,check,references,run


def report(title,values):
    print(title,"median",round(median(values),5),"range",round(min(values),5),round(max(values),5))
    return median(values)


def main(width=4):
    exe = image(width)/"audit"
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    print("host",sha256(exe.read_bytes()).hexdigest(),"0/1 serial first/full 2/3 verify first/full",
          "4 mixed mismatches 5 mismatch every row")
    trials = []
    for idx,seq in enumerate(references()):
        panel = [(seq[:6],k,DISABLED,None) for k in (1,17)]
        panel += [case(seq,6,k) for k in (1,17)]+[case(seq,6,17,wrong) for wrong in
                   (range(1,17,3) if width==2 else range(2,17,2),range(1,17))]
        orders = [[(rep+i)%6 for i in (0,1,-1,2,-2,3)] for rep in range(6)]
        check(len({ab for order in orders for ab in zip(order,order[1:])})==30,"carryover")
        rows = panel+[panel[i] for order in orders for i in order]
        answers = run(rows,width=width)
        for (_,k,_,_),r in zip(rows,answers,strict=True):
            check(r[:2]==answers[int(k>1)][:2] and r[1]==seq[6:6+k],"trajectory")
        print("seq",idx,"paths",[r[2] for r in answers[:6]],"digest",answers[1][0])
        it = iter(answers[6:])
        for order in orders:
            batch = {i:next(it) for i in order}
            trials.append([batch[j][3:] for j in range(6)])
            print("seq",idx,"order",order,"GPU and wall ms by mode",trials[-1])
    for clock,label in enumerate(("GPU","wall")):
        t = [[x[clock] for x in trial] for trial in trials]
        print(label,"ms")
        for i in range(6):
            report("request "+str(i),[x[i] for x in t])
        serial = [(x[1]-x[0])/16 for x in t]
        group = [(x[3]-x[2])/(16//width) for x in t]
        check(min(serial+group)>0,"unstable times")
        report("serial per row",serial)
        report("perfect per group",group)
        ratio = report("perfect paired feedback ratio",[width*s/g for s,g in zip(serial,group)])
        report("perfect request ratio",[x[1]/x[3] for x in t])
        report("rows required for 2x at zero proposal cost",[2*g/s for s,g in zip(serial,group)])
        report("ms left for proposal per perfect group for 2x",[width*s/2-g for s,g in zip(serial,group)])
        for j in (4,5):
            report("mismatch feedback ratio mode "+str(j),[(x[1]-x[0])/(x[j]-x[2]) for x in t])
        if clock==0:
            print("optimistic GPU screen","PASS" if ratio>=2 else "STOP")
    print("PASS 72 timed requests, 12 warmups excluded, exact transcripts and digests")


if __name__=="__main__":
    main()
