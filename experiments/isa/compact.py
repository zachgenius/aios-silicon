"""E246-249. Lower a guarded row shortcut and rotary/cache fusion into the linked graph."""
import re
import sys
import hashlib
from lookup import (ISA, EXTRA, folder, link, source, digest, require, compile_host,
                    compile_one, save, Path, tempfile, subprocess, ENV, np, prompt, record, snapshot)
from tiles import worker, bench

HOT=1024
BASE=folder("long-candidate")

def lower():
    # Reuse E243's graph hashes, input dependency checks and port analysis.
    code=source(BASE).split("static constexpr size_t rowPorts")[0]
    for tile,method in ((False,"initialRow"),(True,"initialTile")):
        original=(BASE/"straight.inc").read_text()
        section=original.split("void "+("tile" if tile else "row")+"(",1)[1].split("\n",1)[1]
        body=section.splitlines()[:18 if tile else 14]
        new=[body[0]]
        if tile:
            new+=body[9:]
        else:
            calls=body[8:]
            require([int(line.split(",")[1]) for line in calls]==[32,65536,512,32768,256,32768],
                    "indirect widths")
            outputs=[int(calls[j].split(",")[-1].split(")")[0]) for j in (2,4,5)]
            require(outputs==[1192156416,1192152320,1192148224],"row ports")
            new+=["    if(w.lut.row){","        compact("+",".join(map(str,outputs))+");"]
            for j,line in enumerate(calls):
                new.append("    "+line.replace("ordinary","miss").replace("(w.step",f"({j},w.step"))
            new+=["    }else{",*calls,"    }"]
        require(code.count(method+"();")==1,"entry")
        code=code.replace("    "+method+"();","\n".join(new))
        op=r"w\.pre\[14\]" if tile else r"w\.step\[11\]"
        rot=r"    ordinary<3>\("+op+r",(\d+),(\d+),(\d+),(\d+),(\d+)\);\n"
        pair=r"    pair\((\d+),(\d+),(\d+),(\d+)\);"
        count=0
        def replace(m):
            nonlocal count
            nq,q,c,s,out,nk,k,c2,s2,tmp,dest,key,dest2,v=map(int,m.groups())
            rows=256 if tile else 1
            require((c,s,tmp)==(c2,s2,key) and (nq,nk)==(2048*rows,1024*rows)
                    and (dest,dest2)==(count*2,count*2+1),"pair shape")
            for x,n in ((q,nq),(k,nk),(v,nk)):
                require(out+nq*4<=x or x+n*4<=out,"rotary alias")
            count+=1
            return f"    rotateStore({q},{k},{v},{out},{dest});"
        code=re.sub(rot+rot+pair,replace,code)
        require(count==28,"rotary count")
        print("fused layers",tile,count)
    return code

def build():
    # Slice only from a verified E244 build. The deployed worker needs no full token table.
    import json
    manifest=Path("results/2026-12-24-e244-build.txt").read_text()
    src=folder("lookup-trial")
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="compact-")).resolve()
    link(root,BASE)
    (root/"groups.json").hardlink_to(BASE/"groups.json")
    (root/"straight.inc").write_text(lower())
    hashes=[]
    for name,n in (("row",HOT*16384),("rope",32831*1024)):
        size,h=re.search("^"+name+r" (\d+) ([0-9a-f]{64})$",manifest,re.M).groups()
        with (src/(name+".bin")).open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==h and int(size)>=n,"source table")
            f.seek(0)
            data=f.read(n)
        require(len(data)==n,"slice")
        (root/(name+".bin")).write_bytes(data)
        hashes.append(digest(data))
        print(name,n,hashes[-1])
    (root/"lookup.inc").write_text("static constexpr const char* expected[]={"+
                                  ",".join(json.dumps(h) for h in (hashes[0],"",hashes[1]))+"};\n")
    for name in ("rotateStore","compact"):
        raw=compile_one(("#define HOT\n" if name=="compact" else "")+(ISA/"compact.metal").read_text())
        save(root,name,raw)
        print(name,digest(raw))
    compile_host(root,EXTRA+["-DAIOS_LOOKUP","-DAIOS_COMPACT"])
    return root

def check(root):
    cases=[(prompt(4096),4),([0],4),([1023],4),([1024],4),([151935],4),([0,151935,1023],5)]
    cases+=[(prompt(n),4) for n in (21,31,32,128,129,255,256,257,511,512,513,1025)]
    cases+=[([1023],4),(prompt(256),64)]
    wire=b"".join(record(x,k) for x,k in cases)
    print("check",len(cases),digest(wire))
    for name in ("base","fused","compact"):
        exe=(BASE if name=="base" else root)/"window"
        result=subprocess.run([exe,"scores"],input=wire,capture_output=True,timeout=150,
                              env=dict(ENV,AIOS_TAIL="auto",AIOS_LOOKUP=name))
        log=result.stderr.decode()
        require(result.returncode==0 and "Apple M3 Max" in log,log[-500:])
        if name!="base":
            require(log.count("tables "+name+" ")==1,"table load")
        a=np.frombuffer(result.stdout,"<f4").reshape(sum(k for _,k in cases),151936)
        require(np.isfinite(a).all() and a[8:12].tobytes()==a[-68:-64].tobytes(),"isolation")
        if name=="base":gold=a
        print(name,len(a),digest(result.stdout),"max diff",np.max(np.abs(gold-a)),
              "greedy",int((a.argmax(1)==gold.argmax(1)).sum()))
        require(a.tobytes()==gold.tobytes(),"scores")
    print("PASS full vocabulary scores, boundary hits, misses, isolation and max generation")

def timing(pause):
    root=folder("compact-trial")
    configs={"selected":worker(BASE),"fused":worker(root,AIOS_LOOKUP="fused"),
             "compact":worker(root,AIOS_LOOKUP="compact")}
    cases=[prompt(n) for n in (4096,256)]
    t=bench(configs,cases,32,iterations=6,pause=pause)
    for ids in cases:
        n=len(ids)
        for key,ref in (("fused","selected"),("compact","fused"),("compact","selected")):
            diff=np.array(t[n,ref])-np.array(t[n,key])
            print("paired saved ms",pause,n,key,ref,*np.median(diff,axis=0).round(4),
                  "wins",*(diff>0).sum(axis=0))
    print("PASS paired matching 32 outputs")

if __name__=="__main__":
    snapshot()
    stage,=sys.argv[1:]
    if stage=="compact_build":
        root=build()
        check(root)
        Path("build/isa/compact-trial").write_text(str(root)+"\n")
    elif stage in ("compact_time","compact_spaced"):
        timing(.35 if stage=="compact_spaced" else 0)
    else:raise ValueError(stage)
