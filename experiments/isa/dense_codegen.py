"""Generate a SIMD matrix product from the same kernel used by the linked worker."""
from pathlib import Path
GRAPH=Path(__file__).resolve().parents[1]/"graph"
from probes import check as require


def shader(mode,r,c,*,shape=None,dtype="BF16"):
    require(dtype=="BF16" or (dtype=="F32" and "W" in mode),"weight type")
    require(r in (1,2) and c in (1,2),"tile")
    # The archived worker and these specializations share the accumulation loop.
    src=(GRAPH/"window.metal").read_text()
    head=src[:src.index("kernel void appendRows")]
    body=src[src.index("template<uint R,uint C>"):src.index("BLOCK(wideFragments,")]
    for which,var,axis,limit,mat,coord,scalar,transpose in (
            ("A","a","r","R","x","row","float",""),
            ("W","b","c","C","w","col","bfloat",",ulong2(0),true")):
        if which not in mode:
            continue
        # Preserve the buffer ABI and remove the lane offset on the direct operand.
        shift=f"    {var}+={coord}*(z.k/4)+i%32;"
        require(body.count(shift)==1,"panel address")
        body=body.replace(shift,"")
        start=body.index(f"        for(uint {axis}=0;{axis}<{limit};{axis}++)"+'{')
        end=body.index("        }",start)+9
        require(f"{scalar}4 p={var}[" in body[start:end],"panel load")
        body=body[:start]+f"""        for(uint {axis}=0;{axis}<2*{limit};{axis}++){{
            device const {scalar}* src=(device const {scalar}*){var};
            simdgroup_load({mat}[{axis}],src+({coord}+8*{axis})*z.k+j,z.k{transpose});
        }}"""+body[end:]
    if shape is not None:
        m,k=shape
        require(0<m and 0<k and (m|k)%32==0 and m*k<2**32,"dense shape")
        require("z.m" in body and "z.k" in body,"dynamic extents")
        body=body.replace("z.m",f"{m}u").replace("z.k",f"{k}u")
        require("z." not in body,"unresolved product parameter")
    if dtype=="F32":
        body=body.replace("bfloat","float")
    return head+body+f"BLOCK(probe,{r},{c})\n"


def direct_loop(storage,linear,cols,k,fragments):
    """Use exactly the E271 fragment loop, with the captured physical strides."""
    src=shader("AW",2,2,dtype={"bf16":"BF16","float32":"F32"}[storage])
    start=src.index("    simdgroup_float8x8 acc")
    end=src.rindex("    for(uint r=0;r<2*R;r++)")
    body=src[start:end]
    require(body.count("j<z.k;")==1 and body.count("simdgroup_load(")==2,"matrix loop")
    body=body.replace("j<z.k;",f"j<{k//8*8}u;")
    if not linear:
        before="src+(col+8*c)*z.k+j,z.k,ulong2(0),true"
        require(body.count(before)==1,"weight stride")
        body=body.replace(before,f"src+j*{cols}u+col+8*c,{cols}u")
    if storage=="bf16":
        require(body.count("*)b;")==1,"BF16 reader")
        body=body.replace("*)b;","*)b.p;")
    require(fragments in (1,2,4),"fragment count")
    for expr in ("2*R","2*C","R*2","C*2"):
        body=body.replace(expr,str(fragments))
    return body.replace("z.k",f"{k}u")
