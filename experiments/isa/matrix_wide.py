"""E190. Generate the FP32 x BF16 matrix regions for both selected tile geometries."""
from matrix_ops import GRAPH,compile_one,entry,tile,folder,digest,check,STOCK

WIDE="047e43c9cd242622b9d9408c73f3e58cdc74722808de7265de623d2cfadc1842"


def wide(row,col):
    check(row in (0,1) and col in (0,1),"selector")
    slots=((7,11),(2,1),(0,0),(5,10),(9,6),(11,7),(13,14),(15,15))
    result=bytearray()
    for j,(dst,acc) in enumerate(slots):
        r,c=divmod(j,4)
        x=48+4*(r^row)
        w=(62,64,56,58)[c^col]
        result.extend([207,18 if j==2 else 2,84+2*(j==0),dst,0,x+128*(c<3),
                       w+(r==0),acc,68+128*(c==3),66+r,36,1])
    return bytes(result)


def generate(name,base,offset,emit,expected):
    start,body=entry(base,128)
    end=offset+len(emit(0,0))
    check(digest(body)==expected and body[offset:end]==emit(0,0),"unknown matrix allocation")
    return base[:start+offset]+emit(0,0)+base[start+end:]


def main():
    root=folder("scheduled")
    ctl=(GRAPH/"replay.hpp").read_text().split('R"MSL(',1)[1].split(')MSL"',1)[0]
    src=(GRAPH/"window.metal").read_text()+"\n"+ctl
    for name,offset,emit,expected in (("wideFragments",612,wide,WIDE),("squareFragments",700,tile,STOCK)):
        base=(root/(name+".archive")).read_bytes()
        replaced=generate(name,base,offset,emit,expected)
        check(replaced==base,"normal entry")
        _,body=entry(base,128)
        text=src.replace("BLOCK("+name+",","BLOCK(probe,")
        check(text.count("x[r],w[c]")==1,"matrix site")
        for row,col in ((0,0),(1,0),(0,1),(1,1)):
            args=("x[r^1]" if row else "x[r]")+","+("w[c^1]" if col else "w[c]")
            raw=compile_one(text.replace("x[r],w[c]",args))
            _,actual=entry(raw,128)
            code=emit(row,col)
            predicted=body[:offset]+code+body[offset+len(code):]
            check(actual==predicted,"compiler disagrees with emitter")
            print(name,row,col,"generated",len(code),"entry",len(predicted),digest(predicted))
            if row or col:
                try:
                    generate(name,raw,offset,emit,expected)
                except ValueError:
                    continue
                raise ValueError("accepted wrong input")
    print("PASS 8 exact main entries, 6 rejections, 288 matrix bytes across two layouts")


if __name__=="__main__":
    main()
