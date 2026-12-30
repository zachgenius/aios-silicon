"""E154. Bound the two operand selectors in one G15S FP32 x BF16 tile."""
from causal_pack import GRAPH,compile_one
from image import entry
from probes import check,digest,folder

KEY="squareFragments"
START=700
END=START+16*12
STOCK="93c9ec7f7af513d739ca83286fb15cd87378a6f58d5f15d492ecb027e56a6a8c"
# (slot control, output, accumulator) from this one allocation only.
SLOTS=((2,31,47),(2,29,46),(18,25,38),(2,21,42),
       (2,17,34),(2,11,7),(2,7,11),(2,2,1),
       (34,0,0),(2,5,10),(2,9,6),(2,13,14),
       (2,15,15),(2,19,35),(2,23,43),(2,27,39))


def tile(xor_row,xor_col):
    check(xor_row in (0,1) and xor_col in (0,1),"unseen selector")
    code=bytearray()
    for i,(control,dst,acc) in enumerate(SLOTS):
        r,c=divmod(i,4)
        x=0x50+4*((r^2)^xor_row)
        w=0x60+2*(c^xor_col)
        # Preserve the observed first and final-use modifiers by slot.
        code.extend([207,control,86 if i==0 else 84,dst,0,
                     x+128*(c!=3),w+(r!=3),acc,68+128*(c==3),66+(r==3),36,1])
    return bytes(code)


def controls():
    _,base=entry((folder("decoder")/(KEY+".archive")).read_bytes(),128)
    check(digest(base)==STOCK and base[START:END]==tile(0,0),"unrecognized square entry")
    control=(GRAPH/"replay.hpp").read_text().split('R"MSL(',1)[1].split(')MSL"',1)[0]
    src=((GRAPH/"window.metal").read_text()+"\n"+control).replace("BLOCK(squareFragments,","BLOCK(probe,")
    check(src.count("x[r],w[c]")==1,"ambiguous tile")
    result={}
    for r,c in ((0,0),(1,0),(0,1),(1,1)):
        operands=("x[r^1]" if r else "x[r]")+","+("w[c^1]" if c else "w[c]")
        raw=compile_one(src.replace("x[r],w[c]",operands))
        _,body=entry(raw,128)
        offsets=[i for i,(a,b) in enumerate(zip(base,body)) if a!=b]
        check(body==base[:START]+tile(r,c)+base[END:],"compiler layout changed")
        check(offsets==[i+j for i in range(START,END,12) for j,use in [(5,r),(6,c)] if use],
              "unexpected differential")
        print(operands,"bytes",len(body),"changed",len(offsets),"entry",digest(body))
        result[r,c]=raw
    return result


if __name__=="__main__":
    controls()
    print("PASS 4 complete compiler entries, 16 operations each, observed selectors only")
