"""Check every routing length, both banks, fresh state, generation and source inference."""
import subprocess
import torch
from hybrid_replay import link,packet,run,check
from hybrid_validate import DISABLED,references
from match35_check import cases
from sequence_validate import snapshots,errors,fresh
from sequence_paths import image,SMALL


def validate(keys):
    torch.set_num_threads(4)
    seqs=references()
    limits=[1,2,3,4,5,6,7,8,9,15,16,17,31,32,33,61,63,64]
    rows=[(seqs[n%2][:n],1,64,DISABLED) for n in limits]
    rows+=[(seqs[n%2][:n],k,64,DISABLED) for n,k in
           ((1,8),(2,7),(3,5),(4,6),(5,8),(6,59),(7,33),(8,33),(9,33),(16,33),
            (17,33),(32,33),(33,32),(61,4))]
    rows+=[rows[23],(seqs[0][:6],8,64,seqs[0][6]),(seqs[1][:7],8,64,seqs[1][9]),
           (seqs[0][:6],9,4,DISABLED),(seqs[1][:4],3,1,DISABLED)]
    check(len(rows[23][0])==6 and rows[23][1]==59,"reset fixture")
    held=cases()["held"]
    full=[(ids,len(ids_out),64,DISABLED) for _,ids,ids_out in held]
    reference=snapshots(image("chain"),rows,0)
    prefixes=[(seqs[n%2][:n],1,64,DISABLED) for n in range(1,65)]
    first=[ids for ids,_,_ in run(prefixes[:5])]+[[seqs[n%2][n]] for n in range(6,65)]
    for key in keys:
        path=image(key)
        for f in ("step.inc","step.json","data.bin"):
            check((path/f).samefile(image("chain")/f),"E382 dependency "+f)
        print("validate",key)
        for audit in (True,False):
            link(path,scheduled=True,tile=True,sequence=True,step=True,audit=audit,dump=audit)
        actual=snapshots(path,rows,1)
        for row,(raw,ids),(ref,goal) in zip(rows,actual,reference,strict=True):
            a,b=errors(path,raw,ref)
            print("compare",key,len(row[0]),len(ids),row[2],"state",a,"logits",b,"IDs",ids==goal)
            check(ids==goal and max(a,b)<1e-4,"boundary divergence")
        check(actual[23]==actual[-5] and [len(x[1]) for x in actual[-4:-2]]==[1,3],"reset or EOS")
        del actual
        expected=[ids for _,ids in reference]+[goal for _,_,goal in held]
        for result,goal in zip(run(rows+full,path/"generate"),expected,strict=True):
            check(result[0]==goal,"production ID mismatch")
        for n,(result,goal) in enumerate(zip(run(prefixes,path/"generate"),first,strict=True),1):
            check(result[0]==goal,"length "+str(n))
        for bad,msg in [(packet([4]*64,2),"request bounds"),(packet([4],1,0),"request bounds"),
                        (packet([3,248320],1),"token out of range"),(packet([4],1)[:-1],"truncated prompt"),
                        (packet([4],1)+packet([8],64,1),"submission limit")]:
            p=subprocess.run([path/"generate"],cwd="/",input=bad,capture_output=True,timeout=90)
            check(p.returncode==1 and msg in p.stderr.decode(),"invalid request "+msg)
        print("PASS",key,"snapshot cases",len(rows),"held",len(held),"IDs",sum(map(len,expected)),
              "plus all 64 prefixes, reset, EOS, intervals, five invalid records")
    del reference
    fresh(keys,((1,6),(4,6),(6,8),(9,8),(17,8),(33,8)))
    print("PASS short prompts and uncached original model")


if __name__=="__main__":
    validate(SMALL)
