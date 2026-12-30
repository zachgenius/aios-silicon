"""Compare the direct-call image against the interpreter guest and Metal."""
from pathlib import Path
import sys
import numpy as np
from build import check
from generate_guest import verify_guest,run,BASE


def main(root,compiler,image,previous):
    verify_guest(previous,compiler,BASE)
    t=verify_guest(root,compiler)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"graph"))
    from reason import verify
    from test_window import invoke,record
    verify(image)
    run(root,compiler,[],1,status=1)
    run(root,compiler,[151936],1,status=2)
    run(root,compiler,[1]*512,2,status=1)
    run(root,compiler,[1],65,status=1)
    print("PASS empty, vocabulary, position and output guards")
    cases=[("The capital of Italy is",6),("One day",4),("2 + 2 =",3),("Rain",8),("Count the days of the week. "*4,4)]
    first=None
    for text,count in cases:
        ids=t.encode(text,add_special_tokens=False).ids
        out,raw=run(root,compiler,ids,count)
        check(run(previous,compiler,ids,count)==(out,raw),"direct-call drift")
        if first is None:
            first=ids,out,raw
        ref=invoke(image,"scores",record(ids,count))
        values=np.frombuffer(ref,dtype="<f4").reshape(count,-1)
        expected=values.argmax(axis=1).tolist()
        print("input",ids,"guest",out,"metal",expected,"text",repr(t.decode(out)))
        check(out==expected,"trajectory drift")
        a=np.frombuffer(raw,dtype="<f4").astype(float)
        b=values[-1].astype(float)
        rms=float(np.sqrt(np.mean((a-b)**2)))
        peak=float(np.max(np.abs(a-b)))
        print("last logits rms",rms,"max_abs",peak)
        check(peak<0.05 and rms<0.01,"score error")
    ids,out,raw=first
    check(run(root,compiler,ids,len(out))==(out,raw),"replay")
    check(run(root,compiler,ids,len(out),out[0])[0]==out[:1],"EOS")
    print("PASS identical interpreter and direct-call guest bytes, complete feedback, greedy IDs, final logits tolerance, replay and EOS")


if __name__=="__main__":
    main(*(Path(x).resolve() for x in sys.argv[1:]))
