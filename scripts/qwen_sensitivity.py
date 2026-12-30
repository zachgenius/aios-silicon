"""E32 end-to-end precision search and offline trace review."""
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import re
from pathlib import Path
import sys

import qwen_layers as layers
from qwen import check, FIXTURES
from qwen_quant import single, trace
from qwen_layers import ROOT, LIMIT, EOS, storage, fingerprint

IMAGE = "60aaccf2a25a04e42742eb06250fac46330c17a8799aedecdc3279102a8ccf07"
PAIRS = ((8,8),(18,20),(20,18))
BASE = (6,)*28
FIXTURE_HASH = "0c800573262039ae5ec2a31333e0463f1e6f31259870f68b862fcf72c7d65b16"


@dataclass(frozen=True)
class Score:
    hits: int
    error: float
    movement: float = 0.0


def data():
    raw = (ROOT/"sensitivity.tsv").read_bytes()
    check(hashlib.sha256(raw).hexdigest()==FIXTURE_HASH,"changed prompts")
    rows = [s.split("\t") for s in raw.decode().splitlines()]
    check(len(rows)==len({r[0] for r in rows})==len({r[2] for r in rows})==44,"prompt overlap")
    return rows


def histories(lines,split,cap):
    names = [key for key,_,_ in data() if key.startswith(split)]
    histories = list(csv.reader(s for s in lines if s.startswith("history,")))
    check(len(names)==len(histories)==8,"calibration split size")
    result = {}
    for row,case in zip(histories,names):
        _,name,p,n,*ids = row
        p,n = int(p),int(n)
        ids = list(map(int,ids))
        check(name==case and 1<=p<=128-cap and 1<=n<=cap and len(ids)==p+n and
              all(0<=i<151669 for i in ids) and not set(ids[p:-1]).intersection(EOS) and
              (n==cap or ids[-1] in EOS),"wrong reference history")
        result[name] = ids[p:]
    return result


def make_policy(swaps):
    out = list(BASE)
    for pair,choice in swaps:
        check(0<=pair<14 and choice in PAIRS and out[2*pair:2*pair+2]==[6,6],"invalid swap")
        out[2*pair:2*pair+2] = choice
    check(sum(map(storage,out))+372621312==LIMIT,"payload size")
    return tuple(out)


def plan(row,name,policy):
    check(row[:2]==["plan",name] and tuple(map(int,row[2:]))==policy,"wrong plan")


def scan(lines):
    check(single(lines,"E32 scan PASS")=="E32 scan PASS swaps=42 crosschecks=2","unfinished scan")
    check(fingerprint(lines,"history,")=="d7a3aceb84faf43e3a02365734489f46dd525383cde65a7f77267a11dc1c13fa",
          "probe prefix drift")
    references = histories(lines,"probe",3)
    rows = iter(csv.reader(s for s in lines if s.startswith(("plan,","sense,","swap,"))))
    moves = {f"p{i}v{k}":(i,pair) for i in range(14) for k,pair in enumerate(PAIRS)}
    scores,base_errors = {},{}
    for name in ["e30",*moves]:
        plan(next(rows),name,BASE if name=="e30" else make_policy([moves[name]]))
        hits = 0
        errors,shifts = [],[]
        for case,ids in references.items():
            for j,ref in enumerate(ids):
                tag,m,key,k,bf,pred,err,shift = next(rows)
                err,shift = float(err),float(shift)
                check((tag,m,key,int(k),int(bf))==("sense",name,case,j,ref) and
                      0<=int(pred)<151669 and 0<=err<math.inf and 0<=shift<math.inf,"swap result")
                if name=="e30":
                    base_errors[case,j] = err
                    check(shift==0,"base movement")
                baseline = base_errors[case,j]
                check(abs(baseline-err)-1e-10<=shift<=baseline+err+1e-10,"invalid normalized movement")
                hits += int(pred)==ref
                errors.append(err)
                shifts.append(shift)
        n = len(errors)
        score = Score(hits,sum(errors)/n,sum(shifts)/n)
        tag,m,h,total,e,d,full = next(rows)
        check((tag,m,int(h),int(total),int(full))==("swap",name,hits,n,int(name in ("p7v1","p13v2")))
              and math.isclose(score.error,float(e),rel_tol=1e-12)
              and math.isclose(score.movement,float(d),rel_tol=1e-12),"swap summary or parity")
        scores[name] = score
    check(next(rows,None) is None,"extra scan data")
    return moves,scores


def proposals(moves,scores):
    results = {}
    for label in ("greedy","error"):
        def key(name):
            s = scores[name]
            rank = (-s.hits,s.error) if label=="greedy" else (s.error,-s.hits)
            return rank+moves[name]
        chosen = {}
        for name in sorted(moves,key=key):
            i,pair = moves[name]
            chosen.setdefault(i,pair)
            if len(chosen)==3:
                break
        for limit in (1,3):
            policy = make_policy(list(chosen.items())[:limit])
            if policy not in results.values():
                results[f"{label}{limit}"] = policy
    return results


def rank(lines,options):
    check(single(lines,"E32 rank PASS")==f"E32 rank PASS proposals={len(options)} cases=8","ranking stage")
    check(fingerprint(lines,"history,")=="2f9529a826e3f89911bc7eafc39abfc76abdd81d606aa29fa608a603be939abb",
          "ranking prefixes changed")
    refs = histories(lines,"rank",4)
    rows = iter(csv.reader(s for s in lines if s.startswith(("plan,","paired,","quality,"))))
    scores,decisions = {},{}
    for name in ["e30","e31",*options]:
        if name in options:
            plan(next(rows),name,options[name])
        hits,complete,errors = 0,0,[]
        decisions[name] = {}
        for case,ids in refs.items():
            match = True
            for j,ref in enumerate(ids):
                tag,m,key,k,bf,pred,rel = next(rows)
                pred,rel = int(pred),float(rel)
                check((tag,m,key,int(k),int(bf))==("paired",name,case,j,ref)
                      and 0<=pred<151669 and 0<=rel<math.inf,"ranking decision")
                hits += pred==ref
                match &= pred==ref
                errors.append(rel)
                decisions[name][case,j] = pred,rel
            complete += match
        n = len(errors)
        tag,m,h,count,full,err = next(rows)
        mean = sum(errors)/n
        check((tag,m,int(h),int(count),int(full))==("quality",name,hits,n,complete)
              and math.isclose(mean,float(err),rel_tol=1e-12),"ranking summary")
        scores[name] = Score(hits,mean)
        print(f"rank {name} hits={hits}/{n} complete={complete}/8 error={mean:.6f}")
    check(next(rows,None) is None,"extra ranking data")
    winner = min(options,key=lambda name:(-scores[name].hits,scores[name].error,options[name]))
    print("Selected",winner,options[winner])
    return options[winner],decisions[winner]


def compiled(lines,policy,decisions,rank_lines):
    check("model.safetensors: OK" in lines and "tokenizer.json: OK" in lines,"source checksum")
    row = single(lines,"E32 compiled ")
    check(row.startswith(f"E32 compiled tensors=310 blocks=18624512 bytes={LIMIT} matrix_rel=")
          and row.endswith("sha256="+IMAGE) and
          math.isclose(float(row.split("matrix_rel=")[1].split()[0]),0.083476364,rel_tol=1e-6),
          "payload or reconstruction drift")
    check(single(lines,"E32 layout ")==f"E32 layout q4=93 q8=104 norms=113 bindings=28 negative=10 "
          f"checked_bytes={LIMIT} sha256={IMAGE}","incomplete image check")
    plan(single(lines,"plan,").split(","),"e32",policy)
    check(fingerprint(lines,"history,")==fingerprint(rank_lines,"history,"),"changed parity prompts")
    rows = list(csv.reader(s for s in lines if s.startswith("parity,")))
    check(len(rows)==len(decisions) and single(lines,"E32 parity PASS")==
          f"E32 parity PASS decisions={len(decisions)} sha256={IMAGE}","missing deployed comparison")
    for row,((case,j),(pred,rel)) in zip(rows,decisions.items()):
        _,key,index,guess,error = row
        check((key,int(index),int(guess))==(case,j,pred) and
              math.isclose(float(error),rel,rel_tol=1e-12),"deployed decision drift")
    print(f"Checked {LIMIT} bytes and {len(rows)} deployed logit vectors")


VALIDATION = ("q4","e30","e31","e32","q8")
PIECES = {**layers.PIECES,323:b" and",481:b" -",752:b" me",937:b" ?",4710:b" \n\n"}


def ambiguous(text):
    return bool(re.match(rb"\s*[+-]?[0-9]+(?:\.[0-9]|\s*[-+*/])",text))


def held(lines):
    check(single(lines,"E32 held bytes=")==f"E32 held bytes={LIMIT} sha256={IMAGE}"
          and single(lines,"E32 held PASS")=="E32 held PASS cases=28 arithmetic=12 cap=4","validation stage")
    check(fingerprint(lines,"history,")=="74b62d1d19440a41427e5de2531c0e7ba7be58b0878b831d8edde1a0062268ca",
          "changed validation prompt or BF16 history")
    names,expected = layers.tasks([r for r in data() if not r[0].startswith(("rank","probe"))],28)
    answers,texts,correct,errors = layers.evaluate(lines,names,expected,VALIDATION,PIECES,"e32")
    # Post-hoc diagnostic only. The frozen first-integer rule can credit a
    # visible fraction (e.g. 8.5) or a fragment ending in an operator.
    for model,values in answers.items():
        credited = [k for k,v in values.items() if v==expected[k]]
        flagged = {k:texts[model,k] for k in credited
                   if ambiguous(texts[model,k])}
        print(f"{model} unambiguous integer prefixes={len(credited)-len(flagged)}/12 flagged={flagged}")
    for control in ("e30","e31"):
        a,b = correct[control],correct["e32"]
        print(control,"to E32",len(b-a),"gains",len(a-b),"losses")
    return answers,texts,correct,errors


def native(lines):
    archive = single(lines,"E32 archive layers=28 kernels=14 direct=9 indirect=10 device=")
    device = archive.split("device=")[1]
    check(single(lines,"E32 engine ")==f"E32 engine layers=28 device={device} direct=9 indirect=10 "
          f"stride=640 bytes={LIMIT} sha256={IMAGE}","wrong archive or weight image")
    check(single(lines,"E32 PASS ")=="E32 PASS layers=28 admission=8 boundaries=2 immediate_eos=2 isolation=1"
          and single(lines,"E32 standalone ")=="E32 standalone layers=28 modes=3 negative=9 rejected_e30=1 "
          "rejected_e31=1 token_hex=2050617269730a","admission, isolation or deployment checks")
    outputs = {"raw": ([12095,11,323,279],[12095,13,323,279]," Paris, and the",4),
               "chat": (FIXTURES["chat"][2],FIXTURES["chat"][2],"2 + 2 = 4  \nAnswer: 4",16)}
    layers.check_requests(lines,device,outputs)


def controls(lines):
    layers.controls(lines)
    layers.compiled(lines)
    check(single(lines,"E31 standalone ")=="E31 standalone layers=28 modes=3 negative=8 rejected_e30=1 "
          "token_hex=2050617269730a","E31 regression")
    print("E31 payload and standalone results preserved")


def main():
    if len(sys.argv)==3 and sys.argv[1]=="--propose":
        for key,policy in proposals(*scan(Path(sys.argv[2]).read_text().splitlines())).items():
            print(key,*policy)
        return
    if not 2<=len(sys.argv)<=7:
        raise SystemExit("usage: qwen_sensitivity.py SCAN [RANK [COMPILE [HELD [NATIVE [CONTROLS]]]]]")
    moves,scores = scan(trace(sys.argv[1]))
    options = proposals(moves,scores)
    for name in ("e30",*moves):
        s = scores[name]
        print(f"probe {name} hits={s.hits} error={s.error:.6f} movement={s.movement:.6f}")
    for key,policy in options.items():
        print(key,policy)
    if len(sys.argv)>=3:
        ranking = trace(sys.argv[2])
        policy,decisions = rank(ranking,options)
        check(list(policy)==json.loads((ROOT/"sensitivity.json").read_text()),"selected policy drift")
    if len(sys.argv)>=4:
        compiled(trace(sys.argv[3]),policy,decisions,ranking)
    if len(sys.argv)>=5:
        held(trace(sys.argv[4]))
    if len(sys.argv)>=6:
        native(trace(sys.argv[5]))
    if len(sys.argv)>=7:
        controls(trace(sys.argv[6]))


if __name__=="__main__":
    main()
