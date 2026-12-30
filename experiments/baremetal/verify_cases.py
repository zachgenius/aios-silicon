"""Fixed E571 workload. Never use reference outputs to generate proposals."""
from hashlib import sha256
import sys
from pathlib import Path

PROMPTS=[
    ('science','At sunset the sky turns orange because'),
    ('story','Mara found a brass key under the old clock. She'),
    ('reasoning','A farmer packs 36 eggs into boxes of 6. How many boxes does he need?'),
    ('code','def is_palindrome(text: str) -> bool:\n    """Ignore spaces and case."""\n'),
    ('translation','Translate into French: The train will leave the station at noon.'),
    ('explanation','In a database, the difference between a primary key and an index is'),
    ('structured','Write a JSON object for an orange bicycle with three gears:\n{'),
    ('series','The first six prime numbers are 2, 3, 5, 7, 11, and 13. The next'),
    ('repeat','red blue green red blue green red blue green red blue green'),
    ('copy','alpha = 1\nbeta = 2\ngamma = 3\nalpha = 1\nbeta = 2\ngamma = 3\nalpha =')
]
NATURAL=8
LIMIT=32
WARM=(6471,220,15,25,220)


def write(path):
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(path))
    def frame(ids,limit):
        print(len(ids),limit,4294967295,*ids)
    frame(WARM,4)
    for prompts in (PROMPTS,reversed(PROMPTS)):
        for _,text in prompts:
            frame(tokenizer.encode(text,add_special_tokens=False).ids,LIMIT)


def read(path):
    if sha256(path.read_bytes()).hexdigest()!='826e6efba77142eeb87883b3f12e78a28432b70890bac79ec95476b5fdff7cf2':
        raise ValueError('expected the frozen Qwen3 E571 token fixture')
    records=[]
    for line in path.read_text().splitlines():
        n,limit,eos,*ids=map(int,line.split())
        if n!=len(ids) or eos!=4294967295 or not n or limit+n-1>512:
            raise ValueError('fixture')
        records.append((tuple(ids),limit))
    split=1+len(PROMPTS)
    if (len(records)!=1+2*len(PROMPTS) or records[0]!=(WARM,4) or
        records[1:split]!=records[split:][::-1] or any(n!=LIMIT for _,n in records[1:])):
        raise ValueError('rotation')
    return records


def replay(prompt,generated):
    # Independently reconstruct proposal and commit counts from greedy IDs.
    history=list(prompt)+[generated[0]]
    histogram=[0]*4
    matches=0
    i=1
    while i+4<=len(generated):
        continuation=None
        for size in range(min(12,len(history)-1),2,-1):
            suffix=history[-size:]
            end=next((j for j in range(len(history)-1,size-1,-1)
                      if history[j-size:j]==suffix),None)
            if end is not None:
                continuation=(history[end:]*3)[:3]
                break
        take=1
        if continuation:
            for j,token in enumerate(continuation):
                if generated[i+j]!=token:
                    break
                matches+=1
                if i+j+1==len(generated):
                    break
                take+=1
            histogram[take-1]+=1
        history.extend(generated[i:i+take])
        i+=take
    return (*histogram,matches)


if __name__=='__main__':
    write(Path(sys.argv[1]))
