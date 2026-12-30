"""Offline E31 review. Recompute the allocation independently of the compiler."""
import csv
from decimal import Decimal
from functools import lru_cache
import hashlib
import json
import math
import operator
from pathlib import Path
import re
import sys

from qwen import check, FIXTURES
import qwen_mixed
from qwen_quant import single, trace

ROOT = Path(__file__).resolve().parent.parent/"experiments/qwen"
LIMIT = 460701696
IMAGE = "6c8282e7533f9aeccc19eca7de541c73d798e4ed2e270a880ec38575f7021849"
EOS = (151643,151645)
MODELS = ("q4","e30","e31","q8")
# Pieces in the recorded arithmetic continuations, checked against the pinned
# tokenizer. Fail closed on an unfamiliar piece during offline trace review.
PIECES = {**{15+i:bytes([48+i]) for i in range(10)},11:b",",13:b".",198:b"\n",220:b" ",
          271:b"\n\n",608:b" /",773:b" so",1124:b" \\",1318:b"text",2055:b" So",
          4416:b"So",10061:b"Let",151643:b"",151645:b""}


def fingerprint(lines,prefix):
    data = "\n".join(s for s in lines if s.startswith(prefix))
    return hashlib.sha256(data.encode()).hexdigest()


def storage(mask):
    # Added Q8 bytes per family, in the order QKV, out, gate/up, down.
    return sum(n*1024//2 for bit,n in ((2,4096),(4,2048),(8,6144),(16,3072)) if mask&bit)


def fit(lines):
    check(fingerprint(lines,"calibration,")=="6fe2f0c97b8cb068fe6a25d028f08f64e596c8b8ab7ce367ea6a40457da5ac05",
          "calibration prefix changed")
    scores = {}
    for row in lines:
        if row.startswith("cost,"):
            _,l,m,value = row.split(",")
            key = int(l),int(m)
            value = Decimal(value)
            check(key not in scores and value.is_finite() and value>=0,"invalid cost")
            scores[key] = value
    choices = range(0,32,2)
    check(set(scores)=={(i,m) for i in range(28) for m in choices},"missing layer probes")
    requests = [r.split(",") for r in lines if r.startswith("calibration,")]
    check(len(requests)==8 and sum(len(r)-3 for r in requests)==59 and
          all(r[1]==f"cal{i:02}" and int(r[2])==len(r)-3 for i,r in enumerate(requests,1)) and
          single(lines,"E31 calibration ")=="E31 calibration cases=8 positions=59 blocks=28 choices=16",
          "calibration input mismatch")

    @lru_cache(None)
    def solve(i,left):
        if i==28:
            return (Decimal(0) if left==0 else Decimal("Infinity"),())
        candidates = []
        for mask in choices:
            if storage(mask)<=left:
                tail,path = solve(i+1,left-storage(mask))
                candidates.append((tail+scores[i,mask],(mask,)+path))
        return min(candidates)

    best,masks = solve(0,LIMIT-372621312)
    ref = sum(scores[i,6] for i in range(28))
    check(list(masks)==list(map(int,single(lines,"policy,").split(",")[1:])),"non-optimal policy")
    _,_,size,loss,old = single(lines,"E31 optimum ").split()
    check(size==f"bytes={LIMIT}" and math.isclose(float(loss.split("=")[1]),float(best),rel_tol=1e-12)
          and math.isclose(float(old.split("=")[1]),float(ref),rel_tol=1e-12),"objective mismatch")
    print("Q8 counts", [sum(bool(m&b) for m in masks) for b in (2,4,8,16)])
    print("Local score",float(best),"E30",float(ref),"relative reduction",float(1-best/ref))
    print("Verified policy",list(masks))
    for start,end in ((0,10),(10,20),(20,28)):
        counts = [sum(bool(m&b) for m in masks[start:end]) for b in (2,4,8,16)]
        print(f"blocks={start}-{end-1} promotions={counts} units={sum(map(storage,masks[start:end]))//524288} "
              f"e30={sum(scores[i,6] for i in range(start,end)):.7f} "
              f"e31={sum(scores[i,masks[i]] for i in range(start,end)):.7f}")
    if ref>best:
        print(f"Final block share of net reduction={(scores[27,6]-scores[27,masks[27]])/(ref-best):.2%}")
    return list(masks)


def compiled(lines):
    check("model.safetensors: OK" in lines and "tokenizer.json: OK" in lines,"source digest")
    row = single(lines,"E31 compiled ")
    check(row.startswith(f"E31 compiled tensors=310 blocks=18624512 bytes={LIMIT} matrix_rel=")
          and row.endswith("sha256="+IMAGE) and
          math.isclose(float(row.split("matrix_rel=")[1].split()[0]),0.082396709,rel_tol=1e-6),
          "compiled payload")
    check(single(lines,"E31 layout ")==f"E31 layout q4=118 q8=79 norms=113 bindings=28 negative=10 "
          f"checked_bytes={LIMIT} sha256={IMAGE}","incomplete image check")


def fixtures():
    source = (ROOT/"layer_cases.tsv").read_bytes()
    check(hashlib.sha256(source).hexdigest()=="ea3717a85e7aec8176d7fc4f09ef39c8f061e4ee19096f38581f455ba2d92065",
          "fixture set drift")
    rows = csv.reader(source.decode().splitlines(),delimiter="\t",quoting=csv.QUOTE_NONE)
    return tasks([r for r in rows if not r[0].startswith("cal")],24)


def tasks(rows,count):
    expected,names = {},[]
    for name,mode,text in rows:
        names.append(name)
        expr = re.fullmatch(r"(\d+) ([-+*/]) (\d+) =",text)
        if expr:
            a,op,b = expr.groups()
            a,b = int(a),int(b)
            check(mode=="raw" and (op!="/" or (b and a%b==0)),"non-integral task")
            apply = {"+":operator.add,"-":operator.sub,"*":operator.mul,"/":operator.floordiv}
            expected[name] = apply[op](a,b)
    check(len(set(names))==len(names)==count and len(expected)==12,"evaluation split")
    return names,expected


def first_integer(text,stopped):
    match = re.match(rb"\s*([+-]?[0-9]+)",text)
    if not match or (match.end()==len(text) and not stopped):
        return None
    return int(match[1])


def held(lines):
    check(single(lines,"E31 held bytes=")==f"E31 held bytes={LIMIT} sha256={IMAGE}"
          and single(lines,"E31 held PASS")=="E31 held PASS cases=24 arithmetic=12 cap=4","held stage")
    check(fingerprint(lines,"history,")=="2d716d6b0b401829772d95203ec12b79b23d457295690f8f3b676014d423afbf",
          "held prompt or BF16 history changed")
    return evaluate(lines,*fixtures(),MODELS,PIECES,"e31")


def evaluate(lines,names,expected,models,pieces,candidate):
    rows = iter(csv.reader(s for s in lines if s.startswith(("history,","answer,","paired,","quality,"))))
    ref,correct,errors,answers = {},{},{},{}
    answers["bf16"] = {}
    texts = {}

    def record(model,case,predictions):
        tag,m,key,stop,encoded,*ids = next(rows)
        ids = list(map(int,ids))
        check((tag,m,key)==("answer",model,case) and 1<=len(ids)<=4 and all(0<=i<151669 for i in ids)
              and not set(ids[:-1]).intersection(EOS) and (len(ids)==4 or ids[-1] in EOS)
              and stop==("eos" if ids[-1] in EOS else "length"),"bad arithmetic termination")
        # Until the first divergence the two paths use the same model and history.
        for j,guess in enumerate(predictions):
            check(j<len(ids) and ids[j]==guess,"arithmetic branch prefix")
            if guess!=ref[case][j]:
                break
        text = bytes.fromhex(encoded)
        check(all(i in pieces for i in ids) and text==b"".join(pieces[i] for i in ids),
              "arithmetic token decoding mismatch")
        answers[model][case] = first_integer(text,stop=="eos")
        texts[model,case] = text

    for name in names:
        kind,case,p,n,*history = next(rows)
        p,n = int(p),int(n)
        history = list(map(int,history))
        check((kind,case)==("history",name) and 0<p<=124 and 1<=n<=4 and len(history)==p+n
              and all(0<=i<151669 for i in history) and not set(history[p:-1]).intersection(EOS)
              and (n==4 or history[-1] in EOS),"invalid BF16 history")
        ref[name] = history[p:]
        if name in expected:
            record("bf16",name,ref[name])
    for model in models:
        answers[model],correct[model],errors[model] = {},set(),{}
        full = 0
        for case in names:
            pred = []
            for j,token in enumerate(ref[case]):
                kind,m,key,k,bf,guess,rel = next(rows)
                guess,rel = int(guess),float(rel)
                check((kind,m,key,int(k),int(bf))==("paired",model,case,j,token) and
                      0<=guess<151669 and 0<=rel<math.inf,"paired decision")
                pred.append(guess)
                if guess==token:
                    correct[model].add((case,j))
                errors[model][case,j] = rel
            full += pred==ref[case]
            if case in expected:
                record(model,case,pred)
        kind,m,hits,count,complete,mean = next(rows)
        n = len(errors[model])
        avg = sum(errors[model].values())/n
        check((kind,m,int(hits),int(count),int(complete))==
              ("quality",model,len(correct[model]),n,full) and math.isclose(avg,float(mean),rel_tol=1e-12),
              "quality summary")
        print(f"{model} matches={hits}/{n} complete={full}/{len(names)} mean={avg:.6f}")
    check(next(rows,None) is None,"extra held data")
    for model,values in answers.items():
        wrong = {k:(values[k],v) for k,v in expected.items() if values[k]!=v}
        print(f"{model} arithmetic={12-len(wrong)}/12 wrong (prediction,expected)={wrong}")
    print("Per task family, matches in order",models)
    for family in dict.fromkeys(k[:-1] for k in names):
        keys = {t for t in errors[candidate] if t[0][:-1]==family}
        print(family,len(keys),[len(correct[m]&keys) for m in models])
    for group in ("arithmetic","other"):
        keys = {t for t in errors[candidate] if (t[0] in expected)==(group=="arithmetic")}
        print(group,len(keys),[len(correct[m]&keys) for m in models])
    for case in names:
        keys = [k for k in errors[candidate] if k[0]==case]
        print(case,[len(correct[m].intersection(keys)) for m in models],
              [round(sum(errors[m][k] for k in keys)/len(keys),5) for m in models])
    print("Recovered vs E30",sorted(correct[candidate]-correct["e30"]))
    print("Lost vs E30",sorted(correct["e30"]-correct[candidate]))
    return answers,texts,correct,errors


def native(lines):
    archive = single(lines,"E31 archive layers=28 kernels=14 direct=9 indirect=10 device=")
    device = archive.split("device=")[1]
    check(single(lines,"E31 engine ")==f"E31 engine layers=28 device={device} direct=9 indirect=10 "
          f"stride=640 bytes={LIMIT} sha256={IMAGE}","engine, digest or binding mismatch")
    check(single(lines,"E31 PASS ")=="E31 PASS layers=28 admission=8 boundaries=2 immediate_eos=2 isolation=1"
          and single(lines,"E31 standalone ")=="E31 standalone layers=28 modes=3 negative=8 rejected_e30=1 "
          "token_hex=2050617269730a","admission, isolation or deployment checks")
    # Measured free-running trajectories. BF16 follows the deployed model's history here.
    outputs = {"raw": ([12095,11,323,279],[12095,13,323,279]," Paris, and the",4),
               "chat": (FIXTURES["chat"][2],FIXTURES["chat"][2],"2 + 2 = 4  \nAnswer: 4",16)}
    check_requests(lines,device,outputs)


def check_requests(lines,device,outputs):
    rows = iter(csv.reader(s for s in lines if s.startswith(("layer_decision,","layer_request,"))))
    for case,(ids,references,text,cap) in outputs.items():
        p = FIXTURES[case][0]
        errors = []
        for j,(token,bf) in enumerate(zip(ids,references)):
            kind,tag,l,idx,guess,ref,err = next(rows)
            check((kind,tag,l,int(idx),int(guess),int(ref))==("layer_decision",case,"28",j,token,bf)
                  and 0<=float(err)<math.inf,"actual generation mismatch")
            errors.append(float(err))
        kind,tag,l,prompt,limit,n,steps,commits,waits,stop,layers,logits,hits,peak,out = next(rows)
        same = sum(a==b for a,b in zip(ids,references))
        check((kind,tag,l)==("layer_request",case,"28") and
              tuple(map(int,(prompt,limit,n,steps,commits,waits,hits)))==
              (p,cap,len(ids),p+len(ids)-1,1,1,same) and
              stop==("eos" if ids[-1] in EOS else "length") and bytes.fromhex(out).decode()==text,
              "work, stop, text or submission drift")
        check(all(0<=float(x)<1e-3 for x in (layers,logits)) and float(peak)==max(errors),
              "kernel drift or reference error mismatch")
        print(f"{device} {case} steps={steps} stop={stop} layer={layers} logits={logits} text={text!r}")
    check(next(rows,None) is None,"additional native data")


def controls(lines):
    qwen_mixed.controls(lines)
    qwen_mixed.compiled(lines)
    check(single(lines,"E30 standalone ")=="E30 standalone mask=6 modes=3 negative=7 token_hex=2050617269730a",
          "E30 standalone regression")
    print("E30 payload and standalone results preserved")


def main():
    if not 2<=len(sys.argv)<=6:
        raise SystemExit("usage: qwen_layers.py FIT [COMPILE [HELD [NATIVE [CONTROLS]]]]")
    masks = fit(trace(sys.argv[1]))
    check(masks==json.loads((ROOT/"layers.json").read_text()),"policy differs from frozen masks")
    if len(sys.argv)>=3:
        compiled(trace(sys.argv[2]))
    if len(sys.argv)>=4:
        held(trace(sys.argv[3]))
    if len(sys.argv)>=5:
        native(trace(sys.argv[4]))
    if len(sys.argv)>=6:
        controls(trace(sys.argv[5]))


if __name__=="__main__":
    main()
