"""Variable prompt checks including every legal length and both bank parities."""
import subprocess
import torch
from hybrid_replay import check,link,packet,run
from hybrid_validate import DISABLED,references
from sequence_paths import image,LIVE
from sequence_validate import snapshots,errors,fresh


def main():
    torch.set_num_threads(4)
    seqs=references()
    # Disable EOS to check exactly 64 predictions with different prefixes.
    prefixes=[(seqs[n%2][:n],1,64,DISABLED) for n in range(1,65)]
    rows=[(seqs[i%2][:n],k,64,DISABLED) for i,(n,k) in enumerate(
        [(7,1),(8,1),(15,1),(31,1),(32,1),(33,1),(43,1),(61,1),(63,1),(64,1),
         (9,56),(31,34),(32,33),(33,32),(61,4)])]
    rows.extend([rows[0],(seqs[1][:17],6,64,seqs[1][17]),(seqs[0][:33],7,16,DISABLED)])
    for key in LIVE:
        path=image(key)
        print("validating",key)
        link(path,scheduled=True,tile=True,sequence=True,audit=True,dump=True)
        link(path,scheduled=True,tile=True,sequence=True)
        if key==LIVE[0]:
            control=snapshots(path,rows,0)
        actual=snapshots(path,rows,1)
        for (gold,ids),(raw,tokens),row in zip(control,actual,rows,strict=True):
            a,b=errors(path,raw,gold)
            print("compare",key,len(row[0]),len(ids),"state",a,"logits",b,"greedy",tokens==ids)
            check(tokens==ids and max(a,b)<1e-4,"reference")
        check(actual[0]==actual[-3] and len(actual[-2][1])==1,"reset or EOS")
        del actual
        results=run(prefixes,path/"generate")
        for n,(ids,_,_) in enumerate(results,1):
            if n>=6:
                check(ids==[seqs[n%2][n]],"length "+str(n))
        for (ids,_,_),(_,gold) in zip(run(rows,path/"generate"),control,strict=True):
            check(ids==gold,"live production")
        for bad,msg in [(packet(seqs[0][:64],2),"request bounds"),
                        (packet(seqs[1][:13],1,0),"request bounds"),
                        (packet([3]*30+[248320],2),"token out of range"),
                        (packet(seqs[1][:33],1)[:-2],"truncated prompt"),
                        (packet([4],1)+packet([8],64,1),"submission limit")]:
            p=subprocess.run([path/"generate"],cwd="/",input=bad,capture_output=True,timeout=90)
            check(p.returncode==1 and msg in p.stderr.decode(),"invalid request "+msg)
        print("PASS all 64 lengths, known continuation IDs for lengths 6-64, five rejected records",key)
    fresh(LIVE,((7,8),(19,8),(33,8),(61,4)))
    print("PASS variable prompt validation")


if __name__=="__main__":
    main()
