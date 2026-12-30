"""Exact code, differential and numerical tests. Does not submit any GPU work."""
from probes import OPS,rows,reference,check,folder
from survey import FN,product
from image import entry
from alu import Op,disassemble,evaluate,encode,decode,envelope


def analyze(root,key,expected):
    raw=(root/(key+".archive")).read_bytes()
    p,main=entry(raw)
    name,ops=disassemble(main)
    prefix,suffix=envelope(name)
    check(prefix+b"".join(map(encode,ops))+suffix==main,"round trip")
    for row in rows(91):
        check(evaluate(name,ops,row)==expected(row),"semantics "+key)
    print(key,name," | ".join(map(str,ops)))
    return ops


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise RuntimeError("unexpected acceptance")


def tests():
    root=folder("latest")
    for k in OPS:
        analyze(root,k,lambda row:reference(k,row))
    for x,y,z in product(FN,repeat=3):
        key="".join({"+":"a","-":"s","*":"m"}[k] for k in (x,y,z))
        analyze(folder("variants"),key,lambda r:FN[z](FN[x](*r[:2]),FN[y](*r[2:])))
    raw=(root/"add.archive").read_bytes()
    p,main=entry(raw)
    for size in (0,1,7,8,28,p,p+len(main)-1):
        reject(lambda:entry(raw[:size]))
    for i in (0,17,len(main)-1):
        reject(lambda:disassemble(main[:i]+bytes([main[i]^1])+main[i+1:]))
    for value in ("","09011c","09011c0300","09011c0301c0","09011d0300c8","09011e03810402",
                  "09011e0381040000","0901ff03","09021c0300c0","09011c030000"):
        reject(lambda:decode(bytes.fromhex(value)))
    for op in (Op("mul",0,1,50),Op("sub",0,1,2,2),Op("unknown",0,1,2),Op("add",3,0,1)):
        reject(lambda:encode(op))
    print("PASS 41 arithmetic bodies round-tripped and evaluated on 10619 fresh dyadic rows")
    print("PASS 24 malformed image, boundary, encoding and operand checks")


if __name__=="__main__":
    tests()
