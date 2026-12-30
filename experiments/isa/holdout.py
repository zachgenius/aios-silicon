"""Predict reversed-source subtraction on fresh expressions before compiling."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from alu import Op,encode,envelope
from probes import check,slices,rows,SOURCE,DRIVER,replay
from image import entry


def predict(root):
    x=rows(131)
    for lanes,reg in [("xy",1),("xyz",2),("zw",1)]:
        head,end=envelope(lanes)
        op=Op("sub",0,reg,0,tail=True)
        predicted=head+encode(op)+end
        a,b=lanes[-1],lanes[0]
        expr=f"a.{a}-a.{b}"
        print(expr,op,predicted[18:-18].hex())
        source=root/(lanes+".metal")
        lib=root/(lanes+".metallib")
        arc=root/(lanes+".archive")
        source.write_text(SOURCE.replace("EXPR",expr))
        subprocess.run([DRIVER,"build",source,arc],check=True,timeout=30)
        raw=arc.read_bytes()
        start,n=slices(raw)[0x1000017,13]
        lib.write_bytes(raw[start:start+n])
        _,actual=entry(raw)
        check(predicted==actual,"unpredicted main "+actual.hex())
        y,msg=replay(lib,arc,x)
        check(y==tuple(r["xyzw".index(a)]-r["xyzw".index(b)] for r in x),"order")
        print(msg,"predicted all entry bytes")
    print("PASS 3 held-out operand reversals and 777 exact values")


if __name__=="__main__":
    with TemporaryDirectory(dir="build/isa") as tmp:
        predict(Path(tmp))
