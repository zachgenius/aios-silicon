"""Compare the same projection program across archives and launch schedules."""
import hashlib
import json
from pathlib import Path
import re
import sys
import subprocess
import tempfile

from test_binding import deployment,run
from test_cached_window import images
from test_window import prompt,record
from ir import check
from image import entry
from probes import digest,folder


def calls(root):
    table=(root/"prefill.inc").read_text().split("Call calls[]=")[1].split(";")[0]
    return [tuple(map(int,re.findall(r"\d+",s))) for s in re.findall(r"\{\d+,\d+,\d+,\d+,\{[\d,]+\}\}",table)]


def audit():
    _,linked=images()
    base,meta=deployment("decoder")
    direct=calls(linked)
    emitted=calls(base)
    products={p["call"]:p for p in meta["prefill"]["dense"]}
    slots={}
    code=(linked/"straight.inc").read_text().split("void tile(bool select){")[1].split("void mini(")[0]
    pattern=r"product<projectionLayout\[(\d+)\],(\d+)>\(([\d,]+)\);"
    for at,s,operands in re.findall(pattern,code):
        at,s=int(at),int(s)
        m,k,x,w,y=map(int,operands.split(","))
        p=products[at]
        c=emitted[at]
        check((m,k,x,w,y)==(p["cols"],p["k"],c[4],c[5],c[8]) and c[3]==m*256//32,"projection ABI")
        check(slots.setdefault(s,c[0])==c[0],"slot alias")
    check(list(map(int,re.findall(r"product<projectionLayout\[(\d+)\]",code)))==list(products),"projection order")
    check(len(direct)==len(emitted)>0,"program length")
    for i,(a,b) in enumerate(zip(direct,emitted,strict=True)):
        check(a[:3]==b[:3] and a[4:]==b[4:] and (i in products or a[3]==b[3]),"dispatch "+str(i))
    for s,num in slots.items():
        a,b=[(r/f"{key}.archive").read_bytes() for r,key in ((linked,"shape"+str(s)),(base,"prefill"+str(num)))]
        i,x=entry(a)
        j,y=entry(b)
        check(x==y and a[i-64:i]==b[j-64:j],"projection program")
        print("projection",s,num,"main",len(x),digest(x),"constant",digest(a[i-64:i]))
    pairs=re.findall(r"pair\(([\d,]+)\);",code)
    attn=re.findall(r"attend<true>\(([\d,]+)\);",code)
    plan=meta["binding"]["prompt"]
    attention=[op for op in plan if op[0]=="Attention"]
    for (_,i,k,v),pair,query in zip(attention,pairs,attn,strict=True):
        key,val,q,scale,out=emitted[i:i+5]
        check(list(map(int,pair.split(",")))==[k,key[5],v,val[5]] and
              list(map(int,query.split(",")))==[q[4],k,v,scale[5],out[8]],"attention ABI")
    short=folder("bound64")
    narrow=json.loads((short/"manifest.json").read_text())
    for root,m in ((base,meta),(short,narrow)):
        with (root/"data.bin").open("rb") as f:
            check(hashlib.file_digest(f,"sha256").hexdigest()==meta["weights_sha256"]==m["weights_sha256"],"constants")
        print("tile",m["binding"]["tile"],"mutable end",m["prefill"]["memory"]["state_base"])
    check(meta["binding"]["links"]==narrow["binding"]["links"] and meta["step"]==dict(narrow["step"],capacity=256) and
          all(meta["binding"][k]==narrow["binding"][k] for k in ("capacity","heads","kv","dim","states")),"shared ABI")
    print("PASS",len(emitted),"calls",len(products),"products",len(pairs),"paired appends and attention",
          "linked and generated addresses, projection machine code and shared weights")


def variants():
    from binding import link_host
    base,meta=deployment("decoder")
    parent=Path(tempfile.mkdtemp(dir="build/isa",prefix="launch-")).resolve()
    layouts={}
    for product in (128,64):
        for query in (32,256):
            tag=f"p{product}q{query}"
            root=parent/tag
            root.mkdir()
            for p in base.iterdir():
                if p.suffix in (".metallib",".archive") or p.name in ("data.bin","graph.inc","prefill.inc"):
                    (root/p.name).hardlink_to(p)
            layouts[tag]=link_host(root,meta["binding"],meta,product,query)
            print("host",tag,layouts[tag],digest((root/"binding.inc").read_bytes()))
    for n,k in ((4096,32),(513,4),(64,4)):
        wire=record(prompt(n),k)
        gold=run(base,"scores",wire)
        check(len(gold)==151936*4*k,"control size")
        for tag in layouts:
            check(run(parent/tag,"scores",wire)==gold,"launch drift "+tag)
        print("exact",n,k,digest(wire),digest(gold))
    (parent/"hosts.json").write_text(json.dumps(layouts))
    Path("build/isa/launches").write_text(str(parent)+"\n")
    print("PASS four schedules identical weights, archives and score rows")


def time_launch():
    import os
    import numpy as np
    from tiles import bench,worker
    root=folder("launches")
    controls=json.loads((root/"hosts.json").read_text())
    names={}
    for key,sha in controls.items():
        exe=root/key/"window"
        check(digest(exe.read_bytes())==sha,"binary drift")
        names[key]=([exe,"generate"],dict(os.environ))
    _,direct=images()
    names["direct"]=worker(direct)
    check("AIOS_CHECK_CACHE" not in os.environ,"diagnostic timing")
    ns=(4096,512)
    t=bench(names,[prompt(n) for n in ns],32,iterations=6,pause=.15)
    for n in ns:
        for a,b in (("p64q32","p128q32"),("p64q256","p128q256"),("p128q256","p128q32"),
                    ("p64q256","p64q32"),("p64q256","direct")):
            x,y=(np.array(t[n,key]) for key in (a,b))
            print(n,a,"vs",b,"median savings first decode wall GPU",*np.median(y-x,axis=0).round(3),
                  "wins",*(x<y).sum(axis=0))
    print("PASS four schedules and linked control")


def mixed_check():
    import os
    import numpy as np
    from binding import validate_shared
    from test_memory import reject
    base,meta=deployment("decoder")
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="mixed-")).resolve()/"image"
    subprocess.run([sys.executable,"-B","experiments/graph/binding.py","models/qwen3",root,
                    "--tile","256","--short-tile","64"],env=dict(os.environ,HF_HUB_OFFLINE="1"),
                   check=True,timeout=360)
    info=json.loads((root/"manifest.json").read_text())
    b=info["binding"]
    check(info["weights_sha256"]==meta["weights_sha256"] and
          b["launch"]==dict(product=128,query=256) and b["short"]["width"]==64,"mixed settings")
    check(list(root.rglob("*.bin"))==[root/"data.bin"],"constant duplication")
    for j,h in enumerate(b["short"]["archives"]):
        check(digest((root/f"short{j}.archive").read_bytes())==h,"short archive")
    desc=dict(geometry=tuple(b[k] for k in ("heads","kv","dim","states")),links=b["links"])
    validate_shared(b,info,meta,desc)
    reject(lambda:validate_shared(b,info,dict(meta,weights_sha256="bad"),desc))
    reject(lambda:validate_shared(b,info,meta,dict(desc,links=b["links"][::-1])))
    print("worker",b["worker"],"data bytes",(root/"data.bin").stat().st_size,"short archives",
          len(b["short"]["archives"]),"extra file bytes",sum(p.stat().st_size for p in root.glob("short*")
          if p.suffix in (".archive",".metallib")))
    for lengths,k in (([577,1,31,32,33,63,64,65,255,256,257,287,288,319,320,321,512,544,576,64,577],4),
                      ([4096],32)):
        cases=[prompt(n) if n>=5 else [1] for n in lengths]
        wire=b"".join(record(ids,k) for ids in cases)
        scores=run(root,"scores",wire)
        check(len(scores)==len(cases)*k*151936*4 and scores==run(base,"scores",wire),"score drift")
        p=subprocess.run([root/"window","generate"],input=wire,capture_output=True,timeout=180,
                         env=dict(os.environ,AIOS_REPORT_TILES="1"),check=True)
        msg=p.stderr.decode()
        paths=re.findall(r"tiles (\d+) (\d+) (\d+) (\d+)",msg)
        check(msg.count("GPU Apple M3 Max")==1,"worker reuse")
        ids=np.frombuffer(scores,"<f4").reshape(len(cases),k,151936).argmax(2).tolist()
        for n,line,path,expected in zip(lengths,p.stdout.splitlines(),paths,ids,strict=True):
            full,r=divmod(n,256)
            counts=(n,full+int(r>64),int(32<=r<=64),r if r<32 else 0)
            check(tuple(map(int,path))==counts and int(line.split()[2])==sum(counts[1:])+1,"schedule")
            check(list(map(int,line.split()[7:]))==expected,"feedback")
        hashes=[]
        for image in (root,base):
            with tempfile.TemporaryFile(dir="build/isa") as f:
                p=subprocess.run([image/"window","state"],input=wire,stdout=f,stderr=subprocess.PIPE,
                                 timeout=200,check=True)
                print(p.stderr.decode().splitlines()[0])
                check(f.tell()==sum(n+k-1 for n in lengths)*56*8*128*4,"state extent")
                f.seek(0)
                hashes.append(hashlib.file_digest(f,"sha256").hexdigest())
        check(hashes[0]==hashes[1],"state drift")
        print("exact",lengths,k,digest(wire),digest(scores),"state",hashes[0])
    cmd=[sys.executable,"experiments/graph/generate.py",root,"models/qwen3/tokenizer.json",
         "The capital of Italy is","--mode","window","--tokens","12","--eos","13"]
    check(subprocess.check_output(cmd,timeout=60).strip()==b"Rome","client")
    Path("build/isa/mixed").write_text(str(root)+"\n")
    print("PASS one weight file, guards, full rows, tile choices, feedback, active state and EOS")


def mixed_time():
    import os
    import numpy as np
    from tiles import bench,worker
    from gap_graph import fingerprint,command
    from binding import link_host
    base,meta=deployment("decoder")
    root=folder("mixed")
    plan=json.loads((root/"manifest.json").read_text())
    check(plan["binding"]["worker"]==digest((root/"window").read_bytes()),"mixed drift")
    check(plan["weights_sha256"]==meta["weights_sha256"],"weight image")
    check(all(k not in os.environ for k in ("AIOS_REPORT_TILES","AIOS_CHECK_CACHE")),"diagnostics")
    _,direct=images()
    fingerprint()
    subprocess.run(["llama-cli","--version"],check=True)
    # Re-link the single-plan control with the same host source and flags.
    with tempfile.TemporaryDirectory(dir="build/isa") as d:
        tuned=Path(d).resolve()
        for p in root.iterdir():
            if (p.name in ("data.bin","graph.inc","prefill.inc") or
                (p.suffix in (".archive",".metallib") and not p.name.startswith("short"))):
                (tuned/p.name).hardlink_to(p)
        single={key:v for key,v in plan["binding"].items() if key!="short"}
        print("single",link_host(tuned,single,plan,**single["launch"]))
        for n in (64,320,4096):
            wire=record(prompt(n),4)
            check(run(tuned,"scores",wire)==run(root,"scores",wire),"control mismatch")
        def program(p):
            return [p/"window","generate"],dict(os.environ)
        names={"bound":program(base),"p128q256":program(tuned),"mixed":program(root),
               "direct":worker(direct),"llama":command("default")}
        ns=(4096,320,64,512)
        t=bench(names,[prompt(n) for n in ns],32,iterations=6,pause=.15)
    for n in ns:
        x=np.array(t[n,"mixed"])
        for key in names:
            if key=="mixed":continue
            y=np.array(t[n,key])
            fields="first decode wall" if key=="llama" else "first decode wall GPU"
            dims=len(fields.split())
            print(n,"mixed vs",key,"median savings",fields,*np.median(y-x,axis=0).round(3)[:dims],
                  "wins",*(x<y).sum(axis=0)[:dims])
    print("PASS mixed deployment and resident comparisons")


def smoke():
    from test_graph import CASES
    from binding import compile_image
    # A second architecture and a single-plan build still use the fallback.
    base,_=deployment("quantized")
    root=folder("mixed")
    with tempfile.TemporaryDirectory(dir="build/isa") as d:
        path=Path(d).resolve()/"new"
        source,task=CASES["quantized"]
        compile_image(source,task,64,path)
        wire=b"".join(record(list(range(n)),4) for n in (96,1,31,32,64,65,96))
        for mode in ("scores","state"):
            blob=run(path,mode,wire)
            check(blob==run(base,mode,wire),"independent head regression")
            print(mode,len(blob),digest(blob))
    with tempfile.TemporaryDirectory(dir="build/isa") as d:
        for f in root.iterdir():
            if f.name!="short0.archive" and (f.name in ("data.bin","window") or f.suffix in (".archive",".metallib")):
                (Path(d)/f.name).hardlink_to(f)
        p=subprocess.run([Path(d)/"window","generate"],input=record(prompt(64),1),capture_output=True,timeout=60)
        check(p.returncode==1 and not p.stdout and (b"missing archive" in p.stderr or b"strict failure" in p.stderr),
              "missing short archive")
    for n in (64,320):
        ids=prompt(n)
        line=run(root,"generate",record(ids,8)).split()
        target=list(map(int,line[7:]))
        for j in (0,3,7):
            stop=target[j]
            import struct
            wire=struct.pack("<"+"I"*(n+3),n,8,stop,*ids)
            got=list(map(int,run(root,"eos",wire).split()[7:]))
            check(got==target[:target.index(stop)+1],"short EOS")
    print("PASS fallback build, state bytes, missing short archive and six stop cases")


if __name__=="__main__":{"launch_audit":audit,"launch_check":variants,"launch_time":time_launch,"mixed_check":mixed_check,"mixed_time":mixed_time,"mixed_smoke":smoke}[sys.argv[1]]()
