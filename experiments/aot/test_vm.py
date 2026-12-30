"""Bounded search against the AOT model. No elapsed-time measurements."""
from dataclasses import replace
from pathlib import Path
import json
import subprocess
import sys

sys.path.insert(0,str(Path("scripts").resolve()))
from vm_choices import Job,check,IMAGE

root=Path("build/aot/8b")
vocab=json.loads((root/"tokenizer.json").read_bytes())["model"]["vocab"]
ids=tuple(vocab["Ġ"+k] for k in ("pepper","butter","water","sugar"))
base=Job(ids,(4,3,1,1),3,("Salt and","Bread and"))


def execute(jobs,mode="gpu",split=False):
    runner=root/("reason-split" if split else "reason")
    p=subprocess.run([runner,mode,IMAGE],text=True,capture_output=True,
                     input="".join(j.request()+"\n" for j in jobs))
    print(p.stderr,end="",flush=True)
    check(p.returncode==0 and f"vm submissions={len(jobs)} waits={len(jobs)}" in p.stderr,"submission")
    if any(j.allowance for j in jobs):
        width=151936 if mode=="gpu-full" else 4
        prefix=327 if split else 326
        count=(330 if mode=="gpu-full" else 329) if split else 328
        check(f"VM score_commands={count} rows={width} slots=2" in p.stderr and
              f"VM replay prefix={prefix} score={count}" in p.stderr,"wrong compiled scorer")
    lines=p.stdout.splitlines()
    check(len(lines)==len(jobs),"batch size")
    rows=[]
    for i,(job,line) in enumerate(zip(jobs,lines)):
        fields=line.split(",")
        check(fields[:2]==["result",str(i)],"request order")
        job.verify(fields)
        print(line,flush=True)
        rows.append(fields[2:])
    return rows


def release():
    sys.path.insert(0,str(Path("experiments/vm").resolve()))
    from assemble import assemble
    check((root/"choose.rvm").read_bytes()==IMAGE.read_bytes(),"program drift")
    for job,reason in [(replace(base,allowance=129),"forward allowance"),
                       (replace(base,ids=(151669,*ids[1:])),"invalid vocabulary ID"),
                       (replace(base,prompts=(" x"*64," y"*64)),"combined prompt capacity")]:
        p=subprocess.run([root/"reason","gpu",root/"choose.rvm"],text=True,capture_output=True,
                         input=job.request()+"\n")
        check(p.returncode==1 and reason in p.stderr and not p.stdout,"expected "+reason)
        print("PASS rejected",p.stderr.strip(),flush=True)

    symbolic=replace(base,allowance=0,cap=0)
    p=subprocess.run([root/"reason","check",root/"choose.rvm"],text=True,capture_output=True,
                     input=symbolic.request()+"\n")
    check(p.returncode==0 and "compiled gpu=" not in p.stderr and "kernel=score4" not in p.stderr,
          "zero allowance model load")
    symbolic.verify(p.stdout.strip().split(","))
    print("PASS symbolic-only CPU/GPU exhaustion without GPU model initialization",flush=True)

    def choose(*opts):
        args=[sys.executable,"-B","scripts/choose.py","see in the darkness","create a breeze",
              "--cap","5","--item","bell","3","signal sound","--item","clock","2","tell time",
              "--item","fan","4","cool room","--item","lamp","1","light desk",*opts]
        answer=json.loads(subprocess.check_output(args,text=True))
        print("choose",list(opts),answer,flush=True)
        return answer

    legacy=choose("--device","check","--policy","symbolic")
    big=choose("--device","check","--model","8b","--forwards","0")
    check(big.pop("model")=="Qwen3-8B" and big==legacy and not big["forwards"],"CLI compatibility")

    # Same prompts, different input windows. The second instruction reads four
    # different rows. ARM64 computes the entire head for both calls.
    asm=".limits 8 12 0 1 2\nscore r0 0 0\nscore r4 1 4\nli r8 1\nemit r8\nhalt\n"
    other=tuple(vocab["Ġ"+k] for k in ("bell","clock","fan","lamp"))
    image=root/"offset.rvm"
    image.write_bytes(assemble(asm))
    request=" ".join(map(str,(5,*ids,*other)))+"\t"+"\t".join(base.prompts)+"\n"
    p=subprocess.run([root/"reason","check",image],input=request,text=True,capture_output=True)
    print(p.stderr,p.stdout,sep="",end="",flush=True)
    check(p.returncode==0 and "kernel=score4" in p.stderr and "vm submissions=1 waits=1" in p.stderr
          and p.stdout.startswith("result,0,1,5,0,0,3,5,1,1,"),"indirect candidate offset")
    print("PASS both score windows against ARM64",flush=True)
    reply=choose("--model","8b","--policy","neural","--device","gpu")
    check(reply["scoring"]==["qwen","qwen"] and 0<reply["forwards"]<=128 and
          reply["cost"]<=5 and len(set(reply["answer"]))==2,"CLI neural search")
    print("PASS bounded CLI with compiled 8B model")


def suite(stage):
    if stage=="full":
        rows=execute([base],"gpu-full")
        check(tuple(map(int,rows[0][4:6]))==(3,5),"two model calls")
        print("PASS full head control")
        return
    if stage=="release":
        release()
        return
    check(stage in ("score","replay"),"stage")
    jobs=[base,replace(base,prompts=base.prompts[::-1],cap=7),
          replace(base,allowance=2),replace(base,allowance=1),
          replace(base,prompts=base.prompts[::-1],allowance=2),
          replace(base,ids=(ids[2],ids[0],ids[0],ids[1]),cap=0),
          replace(base,allowance=0),base]
    if stage=="replay":
        # E83 only used IDs below the diagnostic head split. Probe the
        # last row before it, the first after it and the last legal row.
        jobs.extend([replace(base,ids=(75967,75968,100000,151668),cap=7),base])
        compact=execute(jobs)
        split=execute(jobs,split=True)
        full=execute(jobs,"gpu-full",split=True)
        check(compact==split==full and compact[0]==compact[-1],"re-lowered score drift")
        saved=Path("results/2026-12-23-aot-vm-score.txt").read_text().splitlines()
        control=[s.split(",")[2:] for s in saved if s.startswith("result,")]
        check(compact[:8]==control[:8]==control[8:],"E83 control mismatch")
        print("PASS 10 jobs across default compact, split compact and split full, E83 replay and high rows")
        return
    compact=execute(jobs)
    full=execute(jobs,"gpu-full")
    check(full==compact,"full vs four-row scores or state")
    check(compact[0]==compact[-1],"A/B/A reuse")
    check([tuple(map(int,r[4:6])) for r in compact]==
          [(3,5),(3,5),(1,2),(0,0),(2,2),(3,5),(0,0),(3,5)],"call slots")
    check(int(compact[0][3])>0 and int(compact[5][3])==12,"backtracking")
    print("PASS eight full/compact GPU pairs, both slots, duplicates, backtracking and isolation")


if __name__=="__main__":
    suite(sys.argv[1])
