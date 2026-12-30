"""Compare every terminal logit at each prefix with an independent FP32 forward pass."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"/"baremetal"))
from compare import request_abi, metadata, require


def response(pkg, ids, vocab):
    abi = request_abi(json.loads((pkg/"guest.json").read_text()))
    req = abi.pack(len(ids), 1, 0xffffffff, 0, 0, *ids, *([0]*(abi.size//4-5-len(ids))))
    cmd = [pkg/"native/host"] if (pkg/"native/host").is_file() else [pkg/"launch",pkg/"guest.bin"]
    raw = subprocess.check_output([*cmd,pkg/"data.bin"],
                                  input=req, stderr=subprocess.PIPE, timeout=180)
    h = abi.unpack_from(raw)
    require(len(raw)==abi.size+4*vocab and h[3:5]==(1,0),"guest response")
    row = np.frombuffer(raw,offset=abi.size,dtype="<f4")
    require(np.isfinite(row).all() and int(row.argmax())==h[-64],"invalid logits")
    return row


def oracle(source, dest, lengths=None, seed=609, eager_experts=False, text=None, generate=False):
    # Optional independent control, never imported by aios or normal review.
    import torch
    from transformers import AutoModelForCausalLM
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"/"freestanding"))
    from survey import sources
    if lengths:
        require(lengths==sorted(set(lengths)) and 1<=lengths[0]<=lengths[-1]<=8192, "prefix lengths")
    origin = sources(source)
    torch.set_num_threads(3)
    model = AutoModelForCausalLM.from_pretrained(str(source),local_files_only=True,
        trust_remote_code=False,dtype=torch.float32,attn_implementation="eager",use_safetensors=True,
        **({"experts_implementation":"eager"} if eager_experts else {})).eval()
    dest.mkdir(parents=True,exist_ok=False)
    with torch.no_grad():
        if lengths:
            if text is not None:
                from tokenizers import Tokenizer
                tokenizer=Tokenizer.from_file(str(source/"tokenizer.json"))
                ids=tokenizer.encode(text,add_special_tokens=False).ids[:lengths[-1]]
                require(len(ids)==lengths[-1],"text shorter than requested prefixes")
            else:
                # A reproducible non-periodic sequence in the shared vocabulary range.
                ids = np.random.Generator(np.random.PCG64(seed)).integers(1,30000,size=lengths[-1]).tolist()
            scores = model(torch.tensor([ids]),use_cache=False).logits[0]
            logits = scores[[n-1 for n in lengths]].float().numpy()
            extra = {}
            if generate:
                require(len(ids)>=15,"need room for seven prompt IDs and eight generated tokens")
                sequence=ids[:7]
                for _ in range(8):
                    row=model(torch.tensor([sequence]),use_cache=False).logits[0,-1]
                    sequence.append(int(row.argmax()))
                extra["generated"]=sequence[7:]
            require(sources(source)==origin, "checkpoint changed")
            np.savez(dest/"prefix.npz", ids=ids, lengths=lengths, logits=logits, source=json.dumps(origin),**extra)
            return
        for i,ids in enumerate(([2,9,4,19,27,6],[785,6722,315,15344,374],[201,42,788,1022,345,984,113,8])):
            logits = model(torch.tensor([ids]),use_cache=False).logits[0].float().numpy()
            require(sources(source)==origin, "checkpoint changed")
            np.savez(dest/f"{i}.npz",ids=ids,logits=logits,source=json.dumps(origin))


def continuation(pkg, info, ids, expected, vm):
    require(len(ids)>=15 and len(expected)==8 and
            all(type(i) is int and 0<=i<info["vocab"] for i in expected),"invalid continuation")
    cli=[sys.executable,"-S",Path(__file__).resolve().parents[1]/"aios"]
    prompts=[ids[:7],ids[1:8],ids[:7]]
    def run(prompt):
        cmd=[*cli,"run",pkg,"--ids",",".join(map(str,prompt)),"--tokens","8"]
        return json.loads(subprocess.check_output(cmd,timeout=180))
    first=run(prompts[0])
    require(first==expected,"generated trajectory mismatch")
    if vm:
        guest=metadata(vm)
        require(all(guest[key]==info[key] for key in ("source","program","files")),
                "different VM source, code or data")
        cmd=[*cli,"session",vm,"--accel","kvm","--cores","4","--tokens","8","--raw-ids"]
        rows=subprocess.check_output(cmd,input="".join(json.dumps(p)+"\n" for p in prompts),
                                     text=True,timeout=240)
        require([json.loads(line) for line in rows.splitlines()]==[first,run(prompts[1]),first],
                "KVM continuation or replay mismatch")
    print(json.dumps(dict(generated=first,kvm_aba=bool(vm))),flush=True)


def check_long_session(package,info,ids,rows):
    """Check the last legal position and recovery from bad requests in one boot."""
    from session_vm import command, Session, NONE, weight_disk
    from check_feedback import digest
    guest=metadata(package)
    index=json.loads((package/"aios.json").read_text())
    require(all(info[k]==guest[k] for k in ("files","program","source","capacity","vocab"))
            and index["kind"]=="session" and all(digest(package/k)==index["files"][k]
                for k in ("vm/disk.img","guest.json","vm/engine.o")),"different guest")
    capacity=info["capacity"]
    require(len(ids)==capacity and 1<len(rows)<27 and max(rows)==capacity,"boundary prefixes")
    def same(result,row):
        checksum=2166136261
        for b in row.tobytes():
            checksum=((checksum^b)*16777619)&0xffffffff
        require(result["ids"]==[int(row.argmax())] and result["checksum"]==checksum,
                "guest prediction or terminal checksum")
        return checksum
    with weight_disk(package) as disk:
        cmd=command(package/"vm/disk.img",disk,4,accel="kvm",cpu="host",
                    memory_mib=index["profile"]["memory_mib"])
        with Session(cmd) as session:
            session.start(4)
            first=min(rows)
            require(first<capacity,"need room for EOS")
            same(session.request(ids[:first],2,eos=int(rows[first].argmax())),rows[first])
            session.request(ids,1,cancel=True)
            bad=session.send(" ".join(map(str,[capacity,2,NONE,*ids])))
            require(b"AIOS REJECT 1\r\n" in bad and b"AIOS IDS" not in bad,"overrun accepted")
            checks=[same(session.request(ids[:n],1),rows[n]) for n in sorted(rows,reverse=True)]
            session.finish()
    print(json.dumps(dict(checksums=checks,eos=True,cancel=True,overflow_rejected=True,
                          replay=True,engine=index["files"]["vm/engine.o"])),flush=True)


def review(pkg, reference, control, vm=None, context_vm=None):
    info = metadata(pkg)
    if control:
        base = metadata(control)
        require(all(info[k]==base[k] for k in ("source","vocab","capacity")), "control mismatch")
    results = []
    for file in reference:
        with np.load(file,allow_pickle=False) as z:
            require(json.loads(z["source"].item()) == info["source"], "oracle checkpoint mismatch")
            ids, logits = z["ids"].tolist(), z["logits"]
            generated = z["generated"].tolist() if "generated" in z else None
            require(not context_vm or ("lengths" in z and len(reference)==1),"need one prefix set")
            require(not vm or generated is not None,"--vm requires a generated reference")
            sparse = "lengths" in z
            lengths = z["lengths"].tolist() if sparse else list(range(1,len(ids)+1))
        require(lengths and lengths==sorted(set(lengths)) and all(type(n) is int for n in lengths)
                and 1<=lengths[0]<=lengths[-1]==len(ids)<=info["capacity"]
                and all(type(i) is int and 0<=i<info["vocab"] for i in ids)
                and logits.shape==(len(lengths),info["vocab"])
                and np.isfinite(logits).all(), "invalid reference")
        if generated is not None:
            continuation(pkg,info,ids,generated,vm)
        terminal={}
        groups = [[i] for i in range(len(lengths))] if sparse else [list(range(len(lengths)))]
        for group in groups:
            def score(package):
                return np.stack([response(package,ids[:lengths[j]],info["vocab"]) for j in group])
            rows = score(pkg)
            if context_vm:
                terminal[lengths[group[0]]]=rows[0]
            ref = logits[group]
            diff = rows.astype(np.float64)-ref
            stats = dict(matches=int(np.sum(rows.argmax(1)==ref.argmax(1))),
                         peak=float(np.abs(diff).max()), rms=float(np.sqrt(np.mean(diff**2))))
            if sparse:
                stats.update(length=lengths[group[0]], top=int(rows.argmax()), expected=int(ref.argmax()))
            else:
                stats["ids"] = ids
            if control:
                old = score(control)
                stats["control_peak"] = float(np.abs(rows-old).max())
                stats["control_bit_exact"] = int(np.all(rows.view("u4")==old.view("u4"),axis=1).sum())
            print(json.dumps(stats),flush=True)
            results.append(stats)
        if context_vm:
            check_long_session(context_vm,info,ids,terminal)
    require(all(s["peak"] <= 0.01 and s["rms"] <= 0.001 for s in results), "logit regression")
    require(all(s["matches"]==(1 if "length" in s else len(s["ids"])) for s in results),"greedy divergence")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    modes = cli.add_subparsers(dest="mode",required=True)
    save = modes.add_parser("oracle",help="optional offline reference environment only")
    save.add_argument("source",type=Path)
    save.add_argument("destination",type=Path)
    save.add_argument("--lengths",type=int,nargs="+",help="review selected prefixes of a seeded sequence")
    inputs=save.add_mutually_exclusive_group()
    inputs.add_argument("--seed",type=int,default=609,help="PCG64 seed for --lengths")
    inputs.add_argument("--text",help="use a tokenizer.json prefix without added special tokens")
    save.add_argument("--eager-experts",action="store_true",help="use the same expert backend as route-review")
    save.add_argument("--generate",action="store_true",help="also check eight greedy steps after seven IDs")
    run = modes.add_parser("review")
    guest=run.add_mutually_exclusive_group()
    guest.add_argument("--context-vm",type=Path,help="compare KVM checksums at full context and test recovery")
    guest.add_argument("--vm",type=Path,help="also check a four-vCPU A/B/A session against fresh runs")
    run.add_argument("package",type=Path)
    run.add_argument("references",nargs="+",type=Path)
    run.add_argument("--control",type=Path)
    args = cli.parse_args()
    if args.mode=="oracle":
        if (args.seed!=609 or args.text is not None or args.generate) and not args.lengths:
            cli.error("--seed, --text and --generate require --lengths")
        oracle(args.source,args.destination,args.lengths,args.seed,args.eager_experts,args.text,args.generate)
    else:
        review(args.package,args.references,args.control,args.vm,args.context_vm)
