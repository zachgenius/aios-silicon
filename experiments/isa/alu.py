"""Empirical M3 Max FP32 subset. Only the forms seen in our bounded probes.

The register labels are local dataflow names. The pair and tail fields
preserve observed scheduling bits without claiming to know their semantics.
"""
from __future__ import annotations
from dataclasses import dataclass
from probes import check


@dataclass(frozen=True)
class Op:
    kind: str
    dst: int
    a: int
    b: int
    c: int | None = None
    pair: bool = False
    tail: bool = False

    def __str__(self):
        args=",".join(f"r{x}" for x in (self.a,self.b,self.c) if x is not None)
        return f"{self.kind} r{self.dst},{args} [{int(self.pair)},{int(self.tail)}]"


def encode(op):
    """Encode one low-register operation into the observed short or extended form."""
    check(op.dst in (0,1,2) and op.a in range(4) and op.b in range(4),"register")
    check(type(op.pair)==type(op.tail)==bool,"flags")
    d=9+16*op.dst
    a,b=1+2*op.a,1+2*op.b
    if op.kind=="negmul":
        check(op==Op("negmul",2,3,2,pair=True,tail=True),"negmul form")
        return bytes([d,a,0x3d,b,0,0xc8])
    if op.kind in ("add","sub","mul"):
        check(op.c is None,"unexpected operand")
        base=0x18+32*op.pair+(op.kind=="mul")
        extra=192*op.tail+8*(op.kind=="sub")
        return bytes([d,a,base+4*bool(extra),b])+ (bytes([0,extra]) if extra else b"")
    check(op.kind in ("fma","fms","fnma") and op.c in (1,2) and not op.pair,"FMA form")
    # The third source byte uses twice the logical register index.
    check(not op.tail or (op.kind=="fma" and op.c==2),"FMA flag")
    extra=op.tail or op.kind!="fma"
    tag=128+int(extra)+16*(op.kind=="fms")
    return bytes([d,a,30,b,tag,2*op.c])+(bytes([2,192*op.tail+8*(op.kind=="fnma")]) if extra else b"")


def decode(buf):
    """Return exactly one instruction and its length, refusing unrecognized fields."""
    check(len(buf)>=4,"truncated")
    d,a,tag,b=buf[:4]
    check(d in (9,25,41) and a in (1,3,5,7) and b in (1,3,5,7),"unknown registers")
    dst,lhs,rhs=(d-9)//16,a//2,b//2
    if tag==30:
        check(len(buf)>=6 and buf[4] in (128,129,145) and buf[5] in (2,4),"FMA")
        n=8 if buf[4]&1 else 6
        check(len(buf)>=n,"short FMA")
        kind="fms" if buf[4]==145 else "fnma" if n==8 and buf[7]==8 else "fma"
        tail=n==8 and buf[7]==192
        op=Op(kind,dst,lhs,rhs,buf[5]//2,tail=tail)
    else:
        check(tag&~37==24,"unknown arithmetic")
        n=6 if tag&4 else 4
        check(len(buf)>=n,"short binary")
        flags=buf[5] if n==6 else 0
        kind="negmul" if tag&1 and flags&8 else "mul" if tag&1 else "sub" if flags&8 else "add"
        op=Op(kind,dst,lhs,rhs,pair=bool(tag&32),tail=bool(flags&192))
    check(encode(op)==buf[:n],"noncanonical or unknown bits")
    return op,n


# Only exact memory/control sequences from E128 are accepted. These are
# opaque bytes, excluded from the disassembler and all instruction edits.
PREFIX={
    "xy":"2ca010066710440000022000590100404000",
    "zw":"2ca010066710440000022000590101404000",
    "xyz":"4ca0100667104400000420005d0100404000",
    "xyzw":"4ca010066710440000042000570100404000",
}
SUFFIX="e7005400010421001100009011000e000000"


def envelope(name):
    return bytes.fromhex(PREFIX[name]),bytes.fromhex(
        SUFFIX if len(name)>2 else SUFFIX.replace("0104","0102"))


def disassemble(main):
    for name in PREFIX:
        head,end=envelope(name)
        if main.startswith(head) and main.endswith(end):
            break
    else:
        raise ValueError("unknown boundary")
    body=main[len(head):-len(end)]
    ops=[]
    while body:
        op,n=decode(body)
        ops.append(op)
        body=body[n:]
    check(1<=len(ops)<=3,"instruction count")
    return name,ops


def evaluate(name,ops,values):
    x=dict(zip("xyzw",values,strict=True))
    regs={j:x[k] for j,k in enumerate(name)}
    for op in ops:
        a,b=regs[op.a],regs[op.b]
        c=0 if op.c is None else regs[op.c]
        regs[op.dst]=dict(add=a+b,sub=a-b,mul=a*b,negmul=-a*b,fma=a*b+c,fms=a*b-c,fnma=c-a*b)[op.kind]
    return regs[0]
