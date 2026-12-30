"""Compare fused alternatives with fresh replay, including both private banks."""
from hashlib import sha256
import numpy as np
from fork_client import ROOT,BANK,VOCAB,FRAME,OFF,check,packet,digest,encode,ask,process
from hybrid_validate import references
from sequence_validate import errors
import json
import struct
import subprocess


def reference(p,ids,k,eos=OFF):
    raw=packet(ids,k,64,eos)
    p.stdin.write(raw[:16]+struct.pack("<I",1)+raw[16:])
    p.stdin.flush()
    frame=p.stdout.read(FRAME)
    h,count,pos,_,_,*seq=p.stdout.readline().split()
    check(len(frame)==FRAME and sha256(frame).hexdigest()==h.decode()
          and int(count)==1 and int(pos)==len(ids)+len(seq)-1,"independent replay")
    return frame,list(map(int,seq))


def trial(prefix,n,b,k):
    ids=prefix[:n]
    with process("dump") as ref,process("fork_dump") as worker,process("fork_generate") as live:
        raw,first=reference(ref,ids,1)
        logits=np.frombuffer(raw,dtype="<f4",offset=2*BANK)
        choices=np.argsort(-logits,kind="stable")[:b].tolist()
        check(choices[0]==first[0],"first choice")
        expected=[]
        peak=[0.,0.]
        values,_,frames=ask(worker,ids,choices,k,dump=True)
        swapped,_,rev=ask(worker,ids,choices[::-1],k,dump=True)
        check(values==swapped[::-1] and frames==rev[::-1],"order or isolation")
        check(ask(live,ids,choices,k)[0]==values,"production")
        greedy,tokens=reference(ref,ids,k+1)
        check(tokens==first+values[0][1] and greedy==frames[0],"unchanged greedy branch")
        for choice,(score,out),frame in zip(choices,values,frames,strict=True):
            check(np.float32(score)==logits[choice],"candidate score")
            fresh,goal=reference(ref,ids+[choice],k)
            err=errors(ROOT,frame,fresh)
            peak=[max(a,c) for a,c in zip(peak,err)]
            check(out==goal and max(err)<1e-4,"fresh replay "+str((choice,err,out,goal)))
            expected.append(out)
        stop=values[0][1][0]
        stopped=ask(live,ids,choices,k,stop)[0]
        check([x[1] for x in stopped]==[y[:y.index(stop)+1] if stop in y else y for y in expected],
              "branch EOS")
        check(ask(live,ids,choices,k)[0]==values,"restart after EOS")
        print("verified",n,b,k,"state and scores",peak,"stop lengths",[len(x[1]) for x in stopped])
        return dict(prefix=ids,choices=choices,k=k,expected=expected)


if __name__=="__main__":
    a,b=references()
    cases=[trial(p,n,w,k) for p in (a,b) for n,w,k in
           ((48,8,1),(47,4,4),(32,8,4),(15,4,8),(1,2,2),(63,1,1))]
    for payload,msg in [(encode([1],[],1),"fork bounds"),(encode([1],[1]*9,1),"fork bounds"),
                        (encode([1],[1]*8,8),"fork bounds"),(encode([1],[VOCAB],1),"token out of range"),
                        (encode([1],[2],1)[:-1],"truncated IDs"),(b"x","truncated header"),
                        (encode([1],[2],1)*65,"submission limit")]:
        p=subprocess.run([ROOT/"fork_generate"],input=payload,capture_output=True,timeout=60)
        check(p.returncode==1 and msg in p.stderr.decode(),"rejection "+msg)
    info=dict(cases=cases,hashes={name:digest(ROOT/name) for name in
              ("data.bin","step.inc","sequence.inc","generate","fork_generate","fork_dump")})
    path=ROOT/"fork_verified.json"
    path.write_text(json.dumps(info,sort_keys=True)+"\n")
    print("panel",digest(path))
    print("PASS scores, both banks, exact greedy path, independent IDs, reversal, EOS and seven rejections")
