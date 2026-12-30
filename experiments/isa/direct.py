"""E138–139. Select observed live ranges and encode an unfused two-input dot."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from image import entry
from probes import check,digest
from reads import CASES,compile_control,delta,source


@dataclass(frozen=True)
class Schedule:
    # Dataflow labels are empirical. Only these observed schedules may ship.
    dst: int
    lhs: tuple
    rhs: tuple
    flags: int

    def body(self,ops):
        check(self in KNOWN and len(ops)==3 and set(ops)<=set("+*"),"schedule")
        # The first product overwrites the output register. Keep the second
        # pair live until its read, then assign the adjacent temporary.
        d=self.dst
        check(d not in self.rhs and len(set(self.lhs+self.rhs))==4,"live source")
        return (binary(ops[0],d,*self.lhs,True,192)
                +binary(ops[1],d+1,*self.rhs,True,self.flags)
                +binary(ops[2],d,d,d+1,False,0))


KNOWN=(
    Schedule(0,(0,2),(1,3),0),
    Schedule(0,(0,5),(1,2),32),
    Schedule(1,(2,1),(5,6),32),
    Schedule(1,(2,1),(7,6),32),
    Schedule(1,(2,1),(7,3),32),
)


def binary(op,d,a,b,pair,flags):
    check(op in "+*" and d in range(3) and a in range(8) and b in range(8)
          and flags in (0,32,192),"operation")
    tag=24+32*pair+4*bool(flags)+(op=="*")
    return bytes([9+16*d,1+2*a,tag,1+2*b])+ (bytes([0,flags]) if flags else b"")


def store(d):
    return bytes([231,0,84,2*d,1,4*(1-d)])+bytes.fromhex("21001100009011000e000000")


def match(main,control):
    choices=[s for s in KNOWN if main.endswith(s.body("+++")+store(s.dst))]
    check(len(choices)==1,"unknown G15S register layout")
    s=choices[0]
    pos=len(main)-len(store(s.dst))-len(s.body("+++"))
    check(pos>=18 and control==main[:pos]+s.body("***")+store(s.dst),"control mismatch")
    return pos,s


def program(root,key,shape):
    with TemporaryDirectory(dir=root) as tmp:
        folder=Path(tmp)
        raw,lib,main=compile_control(folder,"sum",source(shape,"+++"))
        _,_,ctl=compile_control(folder,"product",source(shape,"***"))
    start,s=match(main,ctl)
    body=s.body("**+")
    predicted=main[:start]+body+store(s.dst)
    check(delta(main,predicted)==[(start+2,1),(start+8,1)],"unexpected opcode edits")
    p,_=entry(raw)
    out=raw[:p+start]+body+raw[p+start+len(body):]
    check(entry(out)==(p,predicted),"archive")
    (root/(key+".archive")).write_bytes(out)
    (root/(key+".metallib")).write_bytes(lib)
    print(key,shape,s,"ALU",body.hex(),"archive",digest(out))
    return s


if __name__=="__main__":
    with TemporaryDirectory(dir="build/isa") as tmp:
        used={program(Path(tmp),f"dot{i}",shape) for i,shape in enumerate(CASES)}
        check(used==set(KNOWN),"coverage")
        for s in KNOWN:
            code=s.body("+++")+store(s.dst)
            for a,b in [(code[1:],code),(code,code),(code,code+b"x")]:
                try:
                    match(bytes(18)+a,bytes(18)+b)
                except ValueError:
                    continue
                raise RuntimeError("unexpected layout acceptance")
        print("PASS 7 shape programs, 5 register assignments, 15 invalid controls rejected")
