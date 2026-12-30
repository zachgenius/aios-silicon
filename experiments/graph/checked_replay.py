"""Check GPU request replay against previously verified step records."""
from io import BytesIO
import struct
import subprocess
from ir import check

NO_EOS=0xffffffff


def request(stream,prompt,limit,eos=NO_EOS):
    return struct.pack("<4I"+"I"*len(prompt),stream,len(prompt),limit,eos,*prompt)


def reply(line,expected,eos,submits):
    fields=line.split()
    check(len(fields)==6+len(expected),"reply length")
    size,stopped,actual=map(int,fields[:3])
    check(size==len(expected) and actual==submits and stopped==int(expected[-1]==eos)
          and list(map(int,fields[6:]))==expected,"generation mismatch")
    return [float(f) for f in fields[3:6]]


def verify(root,samples,continuations,seen,*,mode="replay",first_ids=None):
    tests=[]
    for case,sample in enumerate(samples):
        prompt=sample["input_ids"][0].tolist()
        ids=continuations[case]
        if first_ids is not None:
            # Single-token input and a prompt that fills capacity exactly.
            tests.append((case,prompt[:1],1,NO_EOS,[first_ids[case]],case))
            tests.append((case,prompt+ids[:-1],1,NO_EOS,ids[-1:],case^1))
        # Each possible generation endpoint, then the same full run on the
        # other stream. Select an EOS from the output before launching.
        for n in range(1,len(ids)+1):
            tests.append((case,prompt,n,NO_EOS,ids[:n],case))
        tests.append((case,prompt,len(ids),NO_EOS,ids,case^1))
        for stop in sorted({ids[0],ids[-1]}):
            tests.append((case,prompt,len(ids),stop,ids[:ids.index(stop)+1],case^1))
    check(0<len(tests)<=64,"replay verification limit")
    payload=b"".join(request(s,p,n,eos) for _,p,n,eos,_,s in tests)
    for binary in ("audit","run"):
        p=subprocess.run([(root/binary).resolve(),mode],input=payload,capture_output=True,
                         cwd="/",timeout=600)
        print(binary,mode,p.stderr.decode()[:500].strip())
        check(p.returncode==0 and f"requests={len(tests)} mode={mode}".encode() in p.stderr,
              "GPU replay failed")
        stream=BytesIO(p.stdout)
        for case,prompt,_,eos,expected,_ in tests:
            reply(stream.readline(),expected,eos,1)
            if binary=="audit":
                # The final predicted ID has not yet been fed back.
                blob=seen[case,len(prompt)+len(expected)-2]
                check(stream.read(len(blob))==blob,"replay logits or cache drift")
        check(not stream.read(),"unexpected replay output")
    print("PASS one submission, matching IDs, terminal scores and cache for",len(tests),"requests",mode)
    return dict(requests=len(tests),submissions_per_request=1,terminal_bytes_exact=True,
                eos_cases=sum(t[3]!=NO_EOS for t in tests))
