"""Relink the verified generation image. Matrices and single steps share one ABI."""
import json
from pathlib import Path
import re
import subprocess
import sys

from panel import HEADERS,HERE,ISA
from reason import digest
from ir import check


def calls(compiler,name):
    table = (compiler/(name+".inc")).read_text().split("calls[]=")[1]
    return [
        tuple(map(int,(a+","+b).split(","))) for a,b in
        re.findall(r"\{(\d+,\d+,\d+,\d+),\{([\d,]+)\}\}",table)]


def vectors(compiler,dst,plan,replaced,inc,outputs,fragments,head):
    from causal_pack import compile_one,save
    # Identify step weights by their exact offsets in the verified matrix calls.
    pre = calls(compiler,"short")
    step = calls(compiler,"graph")
    weights = {pre[p["call"]][5]:(p["cols"],p["k"]) for p in plan["dense"]}
    check(len(weights)==196,"ambiguous weight aliases")
    covered = set()
    kernels = {}
    for op in step[:-1]:
        if op[5] not in weights:
            continue
        m,k = weights[op[5]]
        check(op[1:4]==(m,2,m*32) and kernels.setdefault(op[0],k)==k,"step projection")
        covered.add(op[5])
    check(covered==set(weights),"step coverage")
    check(all(op[0] not in kernels or op[5] in weights for op in step),"mixed step use")
    inc.append("constexpr bool isVector[]={"+",".join(str(int(i in kernels))
               for i in range(1+max(x[0] for x in step)))+"};")
    inc.append(f"constexpr unsigned outputGroup={outputs};")
    check(head in (1,2,4,8),"head group")
    inc.append(f"constexpr unsigned headGroup={head};")
    if outputs==1:
        return
    src = (HERE/"stream_step.metal").read_text()
    def make(k,packed,group=outputs):
        return compile_one(f"#define K {k}\n#define OUTPUTS {group}\n#define FRAGMENTS {int(packed)}\n"+src)
    compiled = {k:make(k,fragments) for k in set(kernels.values())}
    for index,k in kernels.items():
        name = "op"+str(index)
        replaced.add(name)
        save(dst,name,compiled[k])
    if head==1:
        return
    final = make(1024,False,head)
    for prefix,header in (("op","graph"),("short","short"),("prefill","prefill")):
        op = calls(compiler,header)[-1]
        check(op[1:4]==(151936,2,151936*32) and op[5]==0,"tied final head")
        name = prefix+str(op[0])
        replaced.add(name)
        save(dst,name,final)


def build(image,compiler,dst,width=32,outputs=1,packed=None,stage=False,head=None,parallel=False,group=0):
    sys.path.insert(0,str(ISA))
    from causal_pack import compile_one, save
    from dense_codegen import shader
    for name,sha in HEADERS.items():
        check(digest(compiler/name)==sha,name)
    meta = json.loads((image/"manifest.json").read_text())
    check(group in (0,32,64,128),"projection threadgroup")
    dst.mkdir()
    replaced = set()
    inc = [f"constexpr unsigned matrixTile={width};",f"constexpr unsigned vectorThreads={group};"]
    short = meta["binding"]["short"]
    if packed:
        check(outputs==4 and width in (16,32), "packed geometry")
        stamp = "95600532eac7bc7ab28792af4272f00d784b6ef5cb1a0065511b2cf8f338e073"
        check(digest(packed/"data.bin")==stamp, "E508 permutation")
        inc.append(f'constexpr char streamHash[]="{stamp}";')
        replaced.add("data")
        (dst/"data.bin").symlink_to(packed/"data.bin")
    else:
        inc.append("constexpr auto streamHash=digest;")
    vectors(compiler,dst,short,replaced,inc,outputs,bool(packed),head or outputs)
    if stage:
        check(packed,"staging requires packed weights")
        save(dst,"streamAct",compile_one((HERE/"branch_stage.metal").read_text()))
    if parallel:
        src=(HERE/"stream_pick.metal").read_text()
        for final,key in enumerate(("pickTiles","reducePick")):
            save(dst,key,compile_one(f"#define FINAL {final}\n"+src))
            print("selection",key,digest(dst/(key+".archive")))
    cache = {}
    for prefix,plan,size in (("short",short,256),("prefill",meta["prefill"],512)):
        table = calls(compiler,prefix)
        grids = [0]*len(table)
        depths = [0]*len(table)
        shapes = {}
        for p in plan["dense"]:
            i = p["call"]
            op = table[i]
            n,k = p["cols"],p["k"]
            check(p["rows"]==size and p["tile"]==32 and p["op"]=="linear" and not p["bias"]
                  and p["storage"]=="bf16" and n%32==k%32==0 and
                  op[1:4]==(n*size,2,size*n//32),"matrix ABI")
            check(shapes.setdefault(op[0],(n,k))==(n,k),"shared pipeline")
            grids[i]=op[3]
            depths[i]=k
        check(sum(bool(x) for x in grids)==196,"dense coverage")
        inc.append("constexpr unsigned "+prefix+"Grid[]={"+",".join(map(str,grids))+"};")
        inc.append("constexpr unsigned "+prefix+"Depth[]={"+",".join(map(str,depths))+"};")
        if width==16 or packed:
            for kernel,(n,k) in shapes.items():
                name = prefix+str(kernel)
                replaced.add(name)
                if (n,k) not in cache:
                    src = shader("" if stage else "A" if packed else "AW",width//16,width//16,shape=(n,k))
                    src = src.replace("constant Params& z,","").replace("a,b,o,z,i","a,b,o,i")
                    cache[n,k] = compile_one(src)
                save(dst,name,cache[n,k])
    (dst/"stream.inc").write_text("\n".join(inc)+"\n")
    for path in image.iterdir():
        if path.stem not in replaced and (path.suffix in (".archive",".metallib") or path.name=="data.bin"):
            (dst/path.name).symlink_to(path)
    exe = dst/"window"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-ffp-contract=off",
                    "-Wl,-dead_strip","-framework","Foundation","-framework","Metal","-DAIOS_STREAM",
                    *(["-DAIOS_STREAM_ACT"] if stage else []),
                    *(["-DAIOS_STREAM_PICK"] if parallel else []),
                    "-iquote",compiler,"-iquote",dst,HERE/"bound.mm","-o",exe],check=True)
    print("built",dst.name,digest(exe),"tile",width,"schedule",digest(dst/"stream.inc"))
    return exe
