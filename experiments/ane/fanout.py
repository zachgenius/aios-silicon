"""E196. Discover independent prefix products from a linked tile and its allocation plan."""
import json
from pathlib import Path
import re
import sys
import tempfile
from copy import deepcopy
sys.path[:0]=["experiments/isa","experiments/graph"]
from straight import linked,body,check,digest,folder,compile_host
from optimize import rms_metal

FLAGS=["-DAIOS_JOIN_KV","-DAIOS_AHEAD","-DAIOS_FANOUT","-framework","QuartzCore","-framework","IOSurface"]


def discover(actions,calls,slots,source,rows,vocab):
    # A slot can reuse an address many times. Resolve at the consuming call.
    def resolve(addr,j):
        found=[s for s in slots if s["offset"]==addr and
               ("first" not in s or s["first"]<j<=s["last"])]
        check(len(found)==1,"ambiguous producer")
        return found[0]
    def typed(s,fmt,n):
        return s["storage"]==fmt and s["bytes"]==n
    def constant(s,fmt,n):
        return "first" not in s and typed(s,fmt,n)
    def matches(j,text):
        kernel=calls[j][0]
        line=re.search(r"kernel void k"+str(kernel)+r"\(.*",source)
        return bool(line and line[0].endswith(text+"}"))
    groups={}
    first_state=next(i for i,a in enumerate(actions) if a[0] in (1,2,3,4,6))
    for j,(op,m,d) in enumerate(actions[:first_state]):
        if op!=5:continue
        _,n,num,_,x,w,_,_,y=calls[j]
        norm=resolve(x,j)
        r=norm.get("first",-1)
        if r<0 or actions[r][0]!=0 or not matches(r,rms_metal(d)):continue
        _,nr,argc,_,a,eps,gain,_,z=calls[r]
        embed=resolve(a,r)
        g=embed.get("first",-1)
        expr=(f"long row=b[i/{d}]; if(row<0 || row>={vocab}){{bad(err);o[i]=0;return;}}"
              f"o[i]=a[uint(row)*{d}+i%{d}];")
        if g<0 or actions[g][0]!=0 or not matches(g,expr):continue
        _,ng,arity,_,table,tokens,_,_,o=calls[g]
        check(ng==rows*d and arity==2 and o==a and z==x and nr==rows and argc==3,"prefix")
        check(typed(embed,"float32",rows*d*4) and typed(norm,"float32",rows*d*4),"activation")
        check(tokens==slots[0]["offset"] and slots[0]["first"]==-1 and typed(slots[0],"int64",rows*8),
              "token source")
        for addr,i,fmt,length in [(table,g,"bf16",vocab*d*2),(eps,r,"float32",4),
                                   (gain,r,"bf16",2*d),(w,j,"bf16",2*m*d)]:
            check(constant(resolve(addr,i),fmt,length),"constant shape")
        check(num==2 and n==m*rows and m%32==d%32==0,"product")
        out=resolve(y,j+1)
        consumer=calls[j+1]
        check(out.get("first")==j and out["last"]==j+1 and typed(out,"float32",n*4)
              and j+1<first_state and actions[j+1][0]==0 and consumer[4]==y,"single adjacent consumer")
        for addr in consumer[5:4+consumer[2]]:
            slot=resolve(addr,j+1)
            check(addr+slot["bytes"]<=y or addr>=y+out["bytes"],"aliased consumer")
        groups.setdefault((g,r,d),[]).append((j,m))
    check(len(groups)==1,"expected one eligible prefix group")
    return next(iter(groups.items()))


def build(limit=None,*,key="fanout"):
    base=folder("joined")
    capture=Path("build/capture/e122")
    check((base/"prefill.inc").read_bytes()==(capture/"prefill.inc").read_bytes(),"allocation source")
    source=(base/"prefill.inc").read_text()
    slots=json.loads((capture/"prefill-memory.json").read_text())["slots"]
    rows=json.loads((base/"manifest.json").read_text())["prefill"]["width"]
    actions,calls=linked(base,True)
    vocab=calls[-1][1]
    args=(actions,calls,slots,source,rows,vocab)
    (g,r,d),found=discover(*args)
    print("prefix",g,r,"tile",rows,"width",d,"eligible",found,"products",sum(a[0]==5 for a in actions))
    j=found[0][0]
    for kind in ("state","alias","weight","lifetime","tokens","operator"):
        a,c,s,src,n,v=deepcopy(args)
        def rewrite(i,k,value):
            row=list(c[i]); row[k]=value; c[i]=tuple(row)
        if kind=="state":a[r]=(1,0,0)
        if kind=="alias":rewrite(j+1,5,c[j][8])
        if kind=="weight":rewrite(j,5,c[j][4])
        if kind=="lifetime":next(t for t in s if t.get("first")==j)["last"]+=1
        if kind=="tokens":rewrite(g,5,s[1]["offset"])
        if kind=="operator":src=src.replace(rms_metal(d),"unknown")
        try:discover(a,c,s,src,n,v)
        except ValueError:continue
        raise ValueError("accepted "+kind)
    print("PASS rejected six invalid routes")
    group=found[:limit]
    check(group and len(group)<=8 and (limit is None or limit==len(group)),"group size")
    h=sum(m for _,m in group)
    check(h<=8192 and d*h<=8*1024*1024 and rows*h<=2097152,"ANE envelope")
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="fanout-")).resolve()
    for p in base.iterdir():
        if p.name!="straight.inc" and (p.suffix in (".archive",".metallib",".inc") or p.name=="data.bin"):
            (root/p.name).hardlink_to(p)
    layout={}
    offset=0
    for i,(idx,m) in enumerate(group):
        layout[idx]=(i,offset)
        offset+=m*rows*4
    code=body(root,False,True,False)+body(root,True,True,False,layout)
    check(code.count("w.ahead->consume(")==len(group),"dispatch count")
    (root/"straight.inc").write_text(code)
    indices=",".join(str(t) for t,_ in group)
    widths=",".join(str(m) for _,m in group)
    (root/"fanout.inc").write_text(f"static constexpr unsigned N={rows},D={d},H={h},gather={g},rms={r},"
                                   f"products[]={{{indices}}},widths[]={{{widths}}};\n")
    mil=Path(__file__).with_name("query.mil").read_text()
    mil=mil.replace("[1, 1024, 1, 64]",f"[1, {d}, 1, {rows}]").replace(
        "[2048, 1024, 1, 1]",f"[{h}, {d}, 1, 1]").replace("[1, 2048, 1, 64]",f"[1, {h}, 1, {rows}]")
    (root/"ahead.mil").write_text(mil)
    compile_host(root,FLAGS)
    Path("build/isa",key).write_text(str(root)+"\n")
    print("fanout",len(group),"packed channels",h,"MIL",digest(mil.encode()))


if __name__=="__main__":
    build(int(sys.argv[1]) if len(sys.argv)>1 else None)
