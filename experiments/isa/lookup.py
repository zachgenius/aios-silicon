"""E243/244. Partial evaluation over token and position domains of a linked program."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import sys
import time

from grouped import (folder, digest, linked, require, compile_one, save, link, compile_host,
                     snapshot, subprocess, tempfile, ENV, np, invoke, prompt, record)
from straight import FLAGS
from tiles import worker, bench

ISA = Path("experiments/isa")
META = json.loads((ISA/"layout_hashes.json").read_text())
EXTRA = ["-DAIOS_JOIN_KV", "-DAIOS_GROUPED", "-DAIOS_LONG_SCHEDULE"]


def analyze(base, tile):
    """Propagate runtime dependencies through the actual reused buffer addresses."""
    actions, calls = linked(base, tile)
    code = (base/("prefill.inc" if tile else "graph.inc")).read_text()
    const = int(re.search(r"weights=(\d+)", code)[1])
    inputs = re.findall(r"{(\d+),\d+}", code.split("IO inputs[]=")[1].split("outputs[]=")[0])
    # An unclassified input includes the active mask or persistent state.
    live = {int(x):(d, None) for x,d in zip(inputs, ["T","P"]+["S"]*(len(inputs)-2))}
    deps, users = [], {}
    for i, ((op, _, _), call) in enumerate(zip(actions,calls,strict=True)):
        tags = set()
        for x in call[4:4+call[2]]:
            if x < const:
                continue
            require(x in live, "unbound operand")
            dep, producer = live[x]
            tags.update(dep)
            if producer is not None:
                users.setdefault(producer, []).append(i)
        if op not in (0,5):
            tags.add("S")
        dep = "".join(sorted(tags))
        deps.append(dep)
        live[call[-1]] = (dep, i)
    cut = next(i for i,d in enumerate(deps) if len(d)>1 or "S" in d)
    ports = [(i, deps[i], calls[i][-1]) for i in range(cut)
             if any(j>=cut for j in users.get(i, []))]
    print("tile" if tile else "row", "all linked dependencies", dict(Counter(deps)),
          "prefix", cut, "live ports", ports)
    # This lowering supports an audited dense ABI. Other plans keep the original calls.
    require([d for _,d,_ in ports] == list("TPPTTT"), "unsupported boundary")
    require(deps[:cut] == ["T"]+["P"]*(ports[2][0])+["T"]*(cut-ports[2][0]-1), "domain overlap")
    return cut, ports, calls


def source(base):
    for name, target in META["hashes"].items():
        if not name.endswith(".hpp"):
            require(digest((base/name).read_bytes()) == target, "archive mismatch "+name)
    code = (base/"straight.inc").read_text()
    additional = []
    rowkernels = {}
    for tile, name in ((False, "row"), (True,"tile")):
        cut, ports, calls = analyze(base, tile)
        start = code.index("\n",code.index("void "+name+"("))+1
        end = code.index("    ordinary<3>(w."+("pre" if tile else "step")+f"[{calls[cut][0]}],", start)
        body = code[start:end].splitlines()
        require(len(body)==cut and all("ordinary<" in s or "product<" in s for s in body),"prefix calls")
        split = ports[2][0]+1
        _,cos,sin,q,k,v = [p[-1] for p in ports]
        offsets = [q,k,v,cos,sin]
        rows = 256 if tile else 1
        ranges = sorted((off,off+rows*w*4) for off,w in zip(offsets+[ports[0][-1]],(2048,1024,1024,128,128,1024)))
        require(all(b<=c for (_,b),(c,_) in zip(ranges, ranges[1:])), "overlapping outputs")
        args = ",".join(map(str,offsets))
        additional.append("static constexpr size_t "+name+"Ports[]={"+args+"};")
        flag = "true" if tile else "false"
        method = "initial"+name.title()
        additional.append(f"void {method}(){{")
        additional.extend([body[0], f"    if(w.lut.{name}){{fetch<{flag},true>({args});return;}}",
                           f"    if(w.lut.rope)fetch<{flag},false>({args});else{{",
                           *body[1:split],"    }",*body[split:],"}"])
        code = code[:start]+"    "+method+"();\n"+code[end:]
        if not tile:
            for c in calls[split:cut]:
                if c[2]==2:
                    rowkernels[c[5]]=c[0]
        else:
            # The original single-row dot kernels already index independent
            # vectors by grid row. Batch their launches, keeping the same sum tree.
            extra = []
            for i,line in enumerate(body):
                if "product<" not in line:
                    extra.append(line)
                    continue
                _,n,_,threads,x,w,_,_,y = calls[i]
                require(n*32==threads and w in rowkernels, "projection grid")
                extra.append(f"    if(single)ordinary<2>(w.step[{rowkernels[w]}],{threads},{x},{w},0,{y});")
                extra.append("    else "+line.strip())
            require(len(extra)==cut+3, "three projections")
            additional.extend(["#ifdef AIOS_BAKE","void bake(bool single){", *extra, "}",
                               "static constexpr size_t taps[]={"+args+"};","#endif"])
    return code+"\n"+"\n".join(additional)+"\n"


def tool(root, name, bake=False):
    defs = ["-DAIOS_LOOKUP"]+(["-DAIOS_BAKE"] if bake else [])
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                    *FLAGS,*EXTRA,*defs,"-framework","Metal","-framework","Foundation",
                    "-iquote",root,ISA/"lookup.mm","-o",root/name],check=True,timeout=90)


def build(base, root):
    link(root,base)
    (root/"groups.json").hardlink_to(base/"groups.json")
    (root/"straight.inc").write_text(source(base))
    for name in ("stash","gather","trig"):
        raw=compile_one("#define "+name.upper()+"\n"+(ISA/"lookup.metal").read_text())
        save(root,name,raw)
        print(name,digest(raw))
    tool(root,"bake",True)
    start=time.monotonic()
    subprocess.run([root/"bake",root],env=ENV,check=True,timeout=180)
    print("table generation seconds",round(time.monotonic()-start,4))
    hashes=[]
    for table in ("row","tile","rope"):
        path=root/(table+".bin")
        with path.open("rb") as f:
            sha=hashlib.file_digest(f,"sha256").hexdigest()
        print(table,path.stat().st_size,sha)
        hashes.append('"'+sha+'"')
    require(hashes[0]!=hashes[1],"identical schedules could share storage")
    (root/"lookup.inc").write_text("static constexpr const char* expected[]={"+",".join(hashes)+"};\n")
    compile_host(root,EXTRA+["-DAIOS_LOOKUP"])
    tool(root,"inspect")
    subprocess.run([root/"inspect",root],env=dict(ENV,AIOS_LOOKUP="both"),check=True,timeout=100)


def image():
    root=folder("lookup-trial")
    print("trial binary",digest((root/"window").read_bytes()))
    return root


def negative(root):
    # No modifications to the compiler image. Only the miniature test
    # deployment below has invalid table content.
    def reject(path, data, reason, mode="both"):
        p=subprocess.run([path/"window","generate"],input=data,capture_output=True,
                         env=dict(ENV,AIOS_LOOKUP=mode),timeout=45)
        require(p.returncode!=0 and not p.stdout and reason in p.stderr.decode(),"rejection "+reason)
        print("rejected",reason)
    reject(root,record([],1),"request bounds")
    reject(root,record([0],65),"request bounds")
    reject(root,record([0]*32769,1),"request bounds")
    reject(root,record([151936],1),"token range")
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        dst=Path(tmp)
        link(dst,root)
        for name in ("groups.json","window"):
            (dst/name).hardlink_to(root/name)
        file=dst/"rope.bin"
        for length,reason in ((None,"missing table"),(4,"table length"),(32831*1024,"table digest mismatch")):
            if length:
                with file.open("wb") as f:
                    f.truncate(length)
            reject(dst,record([1],1),reason,"rope")


def verify(base,root):
    rng=np.random.default_rng(244)
    # Largest arena first so table loading is outside the request loop.
    cases=[prompt(4096),[151935],[0,151935,1],prompt(21)]
    cases.extend(rng.integers(0,151936,n).tolist() for n in (31,32,33,128,129,255,256,257,511,512,513,1025))
    cases.append(cases[1])
    payload=b"".join(record(x,5) for x in cases)+record(prompt(256),64)
    rows=len(cases)*5+64
    print("request lengths",list(map(len,cases)), "plus 256+64",digest(payload))
    gold=None
    for mode in ("base","rope","both"):
        exe=(base if mode=="base" else root)/"window"
        p=subprocess.run([exe,"scores"],input=payload,env=dict(ENV,AIOS_TAIL="auto",AIOS_LOOKUP=mode),
                         capture_output=True,timeout=140)
        log=p.stderr.decode()
        require(not p.returncode and "Apple M3 Max" in log,log[-500:])
        data=np.frombuffer(p.stdout,"<f4").reshape(rows,151936)
        require(np.isfinite(data).all() and data[5:10].tobytes()==data[-69:-64].tobytes(),"isolation")
        if mode=="base":
            gold=p.stdout
        else:
            require(f"tables {mode} " in log and log.count("load_ms=")==1,"lookup control")
            print(next(line for line in log.splitlines() if line.startswith("tables ")))
        print(mode,rows,digest(p.stdout))
        require(gold==p.stdout,"logit mismatch")
    negative(root)
    print("PASS full scores, request isolation, corrupt tables and limits")


def timing(base,root):
    configs={"selected":worker(base),"rope":worker(root,AIOS_LOOKUP="rope"),
             "both":worker(root,AIOS_LOOKUP="both")}
    sizes=(4096,256,21)
    t=bench(configs,[prompt(n) for n in sizes],32,iterations=6,pause=.35)
    for n in sizes:
        ref=np.array(t[n,"selected"])
        for name in ("rope","both"):
            alt=np.array(t[n,name])
            print(n,name,"paired saved ms first decode wall firstGPU",*np.median(ref-alt,axis=0).round(5),
                  "speed ratios",*np.median(ref/alt,axis=0).round(5),
                  "wins",*(ref>alt).sum(axis=0),"of 6")
    print("PASS resident comparison with matching histories")


if __name__=="__main__":
    base=folder("long-candidate")
    snapshot()
    stage,=sys.argv[1:]
    if stage=="lookup_build":
        target=Path(tempfile.mkdtemp(dir="build/isa",prefix="lookup-")).resolve()
        build(base,target)
        Path("build/isa/lookup-trial").write_text(str(target)+"\n")
        print("PASS static table materialization and prefix checks")
    elif stage=="lookup_check":
        verify(base,image())
    elif stage=="lookup_time":
        timing(base,image())
    else:
        raise ValueError(stage)
