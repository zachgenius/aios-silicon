"""E210. Lower the linked decode graph to four independent scratch rows and shared BF16 loads."""
from proposal import (BASE,build,Path,snapshot,ENV,require,tempfile,subprocess,reference,
                      request,unpack,np,digest,prompt,sys)
from straight import linked
from simd import kernels,FMA,REDUCE
import re

def lower(root,rows=4):
    require(type(rows) is int and 2<=rows<=8,'window size')
    # Pin ordinary code and state effects. Decline unknown layouts.
    for file,sha in (("graph.inc","a2b9517f718be0ab17edc7ea7e6359106ffb85ab68bf2611d60d93ec9b4507ce"),
                     ("window.inc","1ed7acd3216eeb05be28bd0bf80193876b5b5bb2f6b5285e45812abc745d6d63")):
        require(digest((BASE/file).read_bytes())==sha,"unsupported deployment")
    code=[]
    sizes={}
    src=(BASE/"graph.inc").read_text()
    stride,base=map(lambda n:int(re.search(n+r"=(\d+)",src)[1]),("stateBase","weights"))
    pitch=(stride-base)//4
    for i,shader in kernels(BASE/"graph.inc"):
        if FMA not in shader:continue
        header,body=shader.split("kernel void probe(")
        if not code:code.append(header)
        m=int(re.search(r"row=q%(\d+)",body)[1])
        width=int(re.search(r"row\*(\d+)",body)[1])*4
        require(width%128==0 and m<=pitch and width<=pitch and REDUCE in body,"projection ABI")
        sizes[i]=(m,width)
        # Preserve each lane's original FMA order, component reduction and simd_sum.
        def repeat(expr):return "\n".join(expr.format(r=r) for r in range(rows))
        body=body.replace("float4 acc=0;",repeat("float4 acc{r}=0;"))
        body=body.replace(FMA,repeat("acc{r}=fma(x[j+{r}*"+str(pitch//4)+"],v,acc{r});"))
        body=body[:body.index("float r=simd_sum")]+repeat(
            "float s{r}=simd_sum("+REDUCE.replace("acc","acc{r}")+"); if(!lane)o[q+{r}*"+str(pitch)+"]=s{r};")
        code.append(f"kernel void multi{i}("+body+"\n}\n")
    a,c=linked(BASE,False)
    j=hits=logical=0
    while j<len(a):
        op=a[j][0]
        k,n,argc,threads,x,w,_,_,out=c[j]
        if op==0:
            require(base<=out and out+n*4<=stride,"scratch")
            if k in sizes:
                m,width=sizes[k]
                require(n==m and threads==32*m and argc==2 and base<=x and x+width*4<=stride
                        and w+2*width*m<=base,"bounds")
                logical+=width*m*2
                hits+=1
        elif op==1:
            require(a[j+1][0]==1 and a[j+1][1]!=a[j][1],"joined append")
            j+=1
        elif op==2:
            require([z[0] for z in a[j:j+3]]==[2,3,4],"attention")
            j+=2
        else:raise ValueError("effect")
        j+=1
    require(hits==197 and len(sizes)==6,"coverage")
    (root/"four.metal").write_text("\n".join(code))
    print("shared projections",hits,"logical BF16 bytes/group",logical,"old",logical*rows,
          "scratch stride",pitch*4,"source",digest((root/"four.metal").read_bytes()))

def prepare(root):
    lower(root)
    return build(root,("-DAIOS_WIDE",))

def check(root,inputs):
    a,b,c,d=inputs
    cases=[(a,9),(c,8),(d,11),([42],1),([42],3),(prompt(4096),9),(b,5),(a,9)]
    gold=reference(cases)
    for audit in (True,False):
        jobs=[(2,0),(4,1),(2,2),(2,3),(2,4),(2,5),(3,6),(2,7)]
        if not audit:jobs.extend([(2,1),(4,2)])
        opts=dict(ENV)
        if audit:opts["AIOS_AUDIT_FOUR"]="1"
        result=subprocess.run([root/"probe","generate"],input=b"".join(request(*cases[i],r) for r,i in jobs),
                              env=opts,capture_output=True,timeout=120)
        if result.returncode:print(result.stderr.decode()[-1200:])
        require(result.returncode==0,"four-row test")
        logs=result.stderr.decode().splitlines()
        stats=[l for l in logs if l.startswith("draft ")]
        windows=[int(l.split()[1]) for l in logs if l.startswith("windows ")]
        for (r,i),line,log,w in zip(jobs,result.stdout.splitlines(),stats,windows,strict=True):
            out,_=unpack(line,*cases[i])
            require(out==gold[i] and (w>0)==(cases[i][1]>=5),"tokens or inactive")
            print("audit",audit,"fixture",i,"windows",w,log)
        print("rows",4*sum(windows),"audit",audit)
    print("PASS audited full logits and independent greedy replay")

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
        root=Path(tmp).resolve()
        check(root,prepare(root))
    snapshot()
