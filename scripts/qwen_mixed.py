"""Recompute the E30 paired screen and held-out scores without loading weights."""
import csv
import math
import hashlib
import sys

from qwen import check, FIXTURES, SHA
from qwen_quant import IMAGES, single, trace, compile_check

COUNTS = (151936*1024, 28*4096*1024, 28*2048*1024, 28*6144*1024, 28*3072*1024)
SCREEN = ("france", "chat")
HELD = ("japan", "opposite", "water", "primes", "story", "sum")
EOS = (151643,151645)
IMAGE = "e6d7009ab590fd4903fe63cb92373364f2dc1001c6a23cc1f87f77c148962f42"
# Pin the actual tokenizer inputs and BF16 reference IDs for replay review.
HISTORIES = {
    "screen": "69f7f3e0839fb2902922759ca40620a7397c5742010539e85c7d1d77ef5548d2",
    "held": "449597ffd2258070034e2e9e696663db79538f2adca2418ecbebdad6026bc859",
}


def promoted(mask):
    return sum(n for i,n in enumerate(COUNTS) if mask & (1<<i))


def paired(lines, selected=None):
    cases = SCREEN if selected is None else HELD
    stage = "screen" if selected is None else "held"
    check(single(lines,"E30 PASS stage=")==f"E30 PASS stage={stage} cases={len(cases)}","wrong stage")
    histories = "\n".join(s for s in lines if s.startswith("prefix,"))
    check(hashlib.sha256(histories.encode()).hexdigest()==HISTORIES[stage],"reference history drift")
    candidates = [m for m in range(1,31) if m.bit_count()<=2 and 2*promoted(m)<=sum(COUNTS)]
    masks = [0,*(candidates if selected is None else [selected]),31]
    check(len(candidates)==14 and promoted(31)==595984384,"candidate set")
    ref = {}
    rows = iter(csv.reader(s for s in lines if s.startswith(("prefix,","mix,","score,"))))
    for case in cases:
        kind,tag,p,n,*history = next(rows)
        p,n = int(p),int(n)
        history = list(map(int,history))
        cap = 16 if case=="chat" else 4
        check((kind,tag)==("prefix",case) and len(history)==p+n and 1<=p<=128-cap and
              1<=n<=cap and all(0<=v<151669 for v in history),"invalid history")
        ref[case] = history[p:]
        check(not set(ref[case][:-1]).intersection(EOS) and (n==cap or history[-1] in EOS),"BF16 stop")
        if case in SCREEN:
            expected,_,ids = FIXTURES["raw" if case=="france" else "chat"]
            check(p==expected and ref[case]==ids[:cap],"original trajectory drift")
    rank,correct = {},{}
    for mask in masks:
        per_case,errors,means = [],[],[]
        correct[mask] = set()
        for case,ids in ref.items():
            hits = 0
            for j,token in enumerate(ids):
                kind,tag,m,i,bf,guess,rel = next(rows)
                check((kind,tag,int(m),int(i),int(bf))==("mix",case,mask,j,token) and
                      0<=int(guess)<151669 and 0<=float(rel)<math.inf,"invalid paired decision")
                if int(guess)==token:
                    correct[mask].add((case,j))
                    hits += 1
                errors.append(float(rel))
            per_case.append(hits)
            means.append(round(sum(errors[-len(ids):])/len(ids),5))
        kind,m,count,size,hits,n,full,mean,source = next(rows)
        payload = IMAGES[4][0]+promoted(mask)//2
        same = sum(per_case)
        complete = sum(k==len(v) for k,v in zip(per_case,ref.values()))
        err = sum(errors)/len(errors)
        check(kind=="score" and tuple(map(int,(m,count,size,hits,n,full)))==
              (mask,promoted(mask),payload,same,len(errors),complete) and
              math.isclose(err,float(mean),rel_tol=1e-12) and
              source==("identical" if mask==selected else "virtual"),"score or deployment mismatch")
        print(f"{stage} mask={mask:2} bytes={payload} hits={same}/{len(errors)} "
              f"complete={complete}/{len(cases)} mean={err:.6f} per_case={per_case}")
        if selected is not None:
            print(f"  case mean errors {means}")
        if mask in candidates:
            rank[mask] = (-same,err,payload,mask)
    check(next(rows,None) is None,"surplus data")
    if selected is not None:
        print("Recovered vs Q4",sorted(correct[selected]-correct[0]))
        print("Lost vs Q4",sorted(correct[0]-correct[selected]))
    return min(rank,key=rank.get)


def compiled(lines):
    check("model.safetensors: OK" in lines and "tokenizer.json: OK" in lines,"source checksum")
    row = single(lines,"E30 compiled ")
    check(row.startswith("E30 compiled mask=6 tensors=310 blocks=18624512 bytes=460701696 matrix_rel=")
          and row.endswith("sha256="+IMAGE) and
          math.isclose(float(row.split("matrix_rel=")[1].split()[0]),0.0836991659,rel_tol=1e-5),
          "wrong mixed payload")
    check(single(lines,"E30 layout ")=="E30 layout mask=6 q4=85 q8=112 norms=113 negative=4 "
          "checked_bytes=460701696 sha256="+IMAGE,"incomplete byte check")


def native(lines,screen):
    archive = single(lines,"E30 archive mask=6 kernels=14 direct=9 indirect=10 device=")
    device = archive.split("device=")[1]
    check(single(lines,"E30 engine ")==f"E30 engine mask=6 device={device} direct=9 indirect=10 "
          f"stride=640 bytes=460701696 sha256={IMAGE}","engine binding")
    check(single(lines,"E30 PASS ")=="E30 PASS mask=6 admission=8 boundaries=2 immediate_eos=2 isolation=1"
          and single(lines,"E30 standalone ")=="E30 standalone mask=6 modes=3 negative=7 token_hex=2050617269730a",
          "missing isolation, limits or standalone checks")
    outputs = {"raw": ([12095,11,323,279]," Paris, and the"),
               "chat": (FIXTURES["chat"][2],"2 + 2 = 4  \nAnswer: 4")}
    rows = iter(csv.reader(s for s in lines if s.startswith(("mixed_decision,","mixed,"))))
    for case,(ids,text) in outputs.items():
        p,_,original = FIXTURES[case]
        cap = 4 if case=="raw" else 16
        prefix = "france" if case=="raw" else "chat"
        same,errors,shared = 0,[],True
        for j,token in enumerate(ids):
            kind,tag,m,idx,guess,ref,err = next(rows)
            check((kind,tag,m,int(idx),int(guess))==("mixed_decision",case,"6",j,token) and
                  0<=int(ref)<151669 and 0<=float(err)<math.inf,"native trajectory drift")
            if shared:
                paired_row = single(screen,f"mix,{prefix},6,{j},").split(",")
                check(int(ref)==original[j] and paired_row[4:6]==[ref,guess] and
                      math.isclose(float(paired_row[6]),float(err),rel_tol=1e-6),"screen/native disagreement")
                shared = ref==guess
            same += ref==guess
            errors.append(float(err))
        kind,tag,m,prompt,limit,n,steps,commits,waits,stop,layers,logits,hits,peak,out = next(rows)
        check((kind,tag,m)==("mixed",case,"6") and
              tuple(map(int,(prompt,limit,n,steps,commits,waits,hits)))==
              (p,cap,len(ids),p+len(ids)-1,1,1,same) and
              stop==("eos" if ids[-1] in EOS else "length") and bytes.fromhex(out).decode()==text,
              "request work, stop or text mismatch")
        check(all(0<=float(x)<1e-3 for x in (layers,logits)) and float(peak)==max(errors),
              "kernel drift or inconsistent BF16 error")
        print(f"{device} {case} steps={steps} stop={stop} layer={layers} logits={logits} text={text!r}")
    check(next(rows,None) is None,"extra generation")


def controls(lines):
    for bits in (8,4):
        compile_check(lines,bits)
    check(SHA in single(lines,"E20 compiled tensors=311 ") and
          "E20 PASS seven malformed checkpoint controls" in lines,"BF16 regression")
    for bits in (16,8,4):
        expected = "200a" if bits==4 else "2050617269730a"
        check(single(lines,f"E30 control bits={bits} ")==
              f"E30 control bits={bits} commands=1 waits=1 token_hex={expected}","first ID drift")
    print("BF16, Q8 and Q4 payloads and autonomous first IDs preserved")


def main():
    if not 2<=len(sys.argv)<=5:
        raise SystemExit("usage: qwen_mixed.py SCREEN [HELD [NATIVE [CONTROLS]]]")
    screen = trace(sys.argv[1])
    selected = paired(screen)
    check(selected==6,"frozen policy changed")
    print(f"frozen mask={selected}, Q8 fraction={promoted(selected)/sum(COUNTS):.3%}")
    if len(sys.argv)>=3:
        held = trace(sys.argv[2])
        compiled(held)
        paired(held,selected)
    if len(sys.argv)>=4:
        native(trace(sys.argv[3]),screen)
    if len(sys.argv)==5:
        controls(trace(sys.argv[4]))


if __name__=="__main__":
    main()
