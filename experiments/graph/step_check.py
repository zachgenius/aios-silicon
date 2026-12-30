"""Check compiled feedback against E375, unbatched replay and the original forward."""
import subprocess
import torch
from hybrid_replay import link,packet,run,check
from hybrid_validate import DISABLED,references
from match35_check import cases
from sequence_paths import image,INITIAL
from sequence_validate import snapshots,errors,fresh


def validate(keys):
    torch.set_num_threads(4)
    seqs=references()
    rows=[(seqs[i%2][:n],k,64,DISABLED) for i,(n,k) in enumerate([
        (6,1),(6,2),(6,3),(6,59),(7,8),(8,7),(19,17),(31,34),(32,1),
        (32,2),(32,33),(33,32),(61,4),(63,2),(64,1)])]
    rows+=[rows[3],(seqs[0][:6],9,64,seqs[0][6]),(seqs[1][:7],8,64,seqs[1][9]),
           (seqs[0][:9],6,4,DISABLED),(seqs[1][:6],3,1,DISABLED)]
    check(seqs[1][9] not in seqs[1][7:9],"early EOS fixture")
    panel=cases()["held"]
    held=[(ids,len(gold),64,DISABLED) for _,ids,gold in panel]
    control=image("parallel")
    gold=snapshots(control,rows,1)
    scalar=snapshots(control,rows,0)
    for key in keys:
        path=image(key)
        print("validate",key)
        for audit in (True,False):
            link(path,scheduled=True,tile=True,sequence=True,step=True,audit=audit,dump=audit)
        actual=snapshots(path,rows,1)
        for row,(raw,ids),(orig,base),(ref,tokens) in zip(rows,actual,gold,scalar,strict=True):
            a,b=errors(path,raw,orig)
            c,d=errors(path,raw,ref)
            print(key,len(row[0]),len(ids),row[2],"state/logits vs E375",a,b,
                  "vs scalar",c,d,"exact",raw==orig,"IDs",ids==base==tokens)
            check(ids==base==tokens and max(a,b,c,d)<1e-4,"feedback divergence")
            if key=="ordered" or len(ids)==1:
                check(raw==orig,"unexpected rounding drift")
        check(actual[3]==actual[15] and [len(x[1]) for x in actual[16:18]]==[1,3],"reset or stop")
        expected=[ids for _,ids in gold]+[target for _,_,target in panel]
        del actual
        for result,target in zip(run(rows+held,path/"generate"),expected,strict=True):
            check(result[0]==target,"production divergence")
        for bad,msg in [(packet([4]*64,2),"request bounds"),(packet([4],1,0),"request bounds"),
                        (packet([3,248320],1),"token out of range"),(packet([4],1)[:-1],"truncated prompt"),
                        (packet([4],1)+packet([8],64,1),"submission limit")]:
            p=subprocess.run([path/"generate"],cwd="/",input=bad,capture_output=True,timeout=90)
            check(p.returncode==1 and msg in p.stderr.decode(),"invalid request "+msg)
        print("PASS",key,"snapshot cases",len(rows),"held",len(held),"IDs",sum(map(len,expected)),
              "reset, EOS, intervals, five invalid records")
    del gold,scalar
    fresh(keys,((7,8),(19,8),(33,8),(61,4)))
    print("PASS compiled feedback and uncached source comparisons")


if __name__=="__main__":
    validate(INITIAL)
