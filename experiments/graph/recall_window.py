"""Paired retrieval probe with an identical suffix and different early facts."""
import json
import sys
from pathlib import Path
import hashlib
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from test_window import ROOT,SOURCE,record,invoke,check
from perf_window import idle_required


def cases():
    t=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    template=json.loads((SOURCE/"tokenizer_config.json").read_text())["chat_template"]
    render=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True).from_string(template)
    def compose(code):
        content=("Memorize the following fact for the question at the end.\n"
                 f"The passcode for the violet lighthouse is {code}.\n"
                 "Unrelated train records follow.\n[FILL]\n"
                 "What is the passcode for the violet lighthouse? Reply with only the six digits.")
        text=render.render(messages=[dict(role="user",content=content)],
                           add_generation_prompt=True,enable_thinking=False)
        a,b=text.split("[FILL]")
        return t.encode(a).ids,t.encode(b).ids
    fill=t.encode("".join(f"Train {j} carries {j%29} bicycles from Rome to Paris.\n"
                          for j in range(3300))).ids
    tests=[]
    for n in (128,4096):
        for code in ("583147","926805"):
            a,b=compose(code)
            k=n-len(a)-len(b)
            check(0<k<len(fill),"filler")
            ids=a+fill[:k]+b
            text=t.decode(ids,skip_special_tokens=False)
            check(len(ids)==n and text.count(code)==1 and code in t.decode(ids[:64]),"fact")
            tests.append((n,code,ids))
        diff=[j for j,(x,y) in enumerate(zip(tests[-2][2],tests[-1][2],strict=True)) if x!=y]
        print(n,"differing positions",diff)
        check(len(diff)==6 and max(diff)<64,"non-identical distractors")
    return t,tests


def main(image=ROOT):
    meta=json.loads((image/"manifest.json").read_text())
    tile=meta["prefill"]["width"]
    tail_min=meta.get("window",{}).get("tail_min") or tile
    t,tests=cases()
    eos=json.loads((SOURCE/"config.json").read_text())["eos_token_id"]
    for n,code,ids in tests:
        idle_required()
        data=record(ids,10)
        print("start",n,code,"sha256",hashlib.sha256(data).hexdigest(),flush=True)
        fields=invoke(image,"generate",data).split()
        tail=1 if n%tile>=tail_min else n%tile
        check(len(fields)==17 and list(map(int,fields[:3]))==[n,10,n//tile+tail+1],"response")
        out=list(map(int,fields[7:]))
        answer=t.decode(out[:out.index(eos)] if eos in out else out).strip()
        print("recall",n,"expected",code,"received",repr(answer),"exact",answer==code,
              "IDs",out,"prefill_ms",float(fields[3]),flush=True)
    print("PASS protocol and paired inputs, review exact answers separately")


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
