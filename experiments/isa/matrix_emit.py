"""E155. Generate an ordinary tile from a deliberately permuted control."""
from pathlib import Path
import subprocess
import tempfile
from causal_pack import save
from matrix_ops import entry,KEY,START,END,tile,controls,digest,folder,check,STOCK


def emit(raw,alternate):
    start,body=entry(raw,128)
    fixed=body[:START]+tile(0,0)+body[END:]
    check(digest(fixed)==STOCK and body[START:END]==tile(1,1),"unexpected diagnostic")
    code=bytearray(tile(0,0))
    if alternate:
        # Only adjacent middle columns in the two interior rows.
        # Preserve the first instruction, row boundaries and last uses.
        for slot in (5,9):
            j=slot*12
            a,b=code[j:j+12],code[j+12:j+24]
            check(a[:3]==b[:3] and a[4:6]==b[4:6] and a[8:]==b[8:],"schedule")
            code[j:j+24]=b+a
    out=raw[:start+START]+code+raw[start+END:]
    check(entry(out,128)==(start,body[:START]+code+body[END:]),"scope")
    return out


def main():
    stock=folder("decoder")
    examples=controls()
    raw=examples[1,1]
    for bad in (examples[0,0],examples[0,1],examples[1,0]):
        try:
            emit(bad,True)
        except ValueError:
            continue
        raise ValueError("accepted a different input layout")
    fixed=emit(raw,False)
    changed=emit(raw,True)
    check(entry(fixed,128)[1]==entry(examples[0,0],128)[1]!=entry(changed,128)[1],"schedule")
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="tiles-")).resolve()
    for label,blob,mode in (("stock",examples[0,0],"normal"),("diagnostic",raw,"flip"),
                            ("restored",fixed,"normal"),("alternate",changed,"normal")):
        path=root/label
        path.mkdir()
        save(path,KEY,blob)
        print(label,mode,"entry",digest(entry(blob,128)[1]),"AIR",digest((path/(KEY+".metallib")).read_bytes()))
        subprocess.run(["build/isa/test_square",stock,path,mode],check=True,timeout=60)
    Path("build/isa/tiles").write_text(str(root)+"\n")
    print("PASS 3 rejected controls, 4 strict programs, scalar products and output guards")


if __name__=="__main__":
    main()
