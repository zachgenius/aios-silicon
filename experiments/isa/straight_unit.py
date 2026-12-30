"""Verify compiler output against the measured builds and reject unsupported linked tables."""
from pathlib import Path
from tempfile import TemporaryDirectory
from straight import body,folder,check,digest


def main():
    root=folder("scheduled")
    for name in ("straight","joined","reused"):
        code="".join(body(root,t,name=="joined",name=="reused") for t in (False,True))
        check(code==(folder(name)/"straight.inc").read_text(),"linked source")
        check("switch(" not in code and "for(" not in code,"operation loop")
        print("reproduced",name,digest(code.encode()))
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)
        originals={s:(root/s).read_text() for s in ("graph.inc","prefill.inc","window.inc","strict.inc")}
        for key,old,new,tile in [
                ("window.inc","{1,0,0},{1,1,0}","{1,0,0},{1,0,0}",False),
                ("window.inc","{2,0,0},{3,0,0}","{2,0,0},{0,0,0}",False),
                ("window.inc","{5,2048,1024}","{5,2048,1023}",True),
                ("strict.inc","blockEnd=29","blockEnd=17",False),
                ("graph.inc","{0,1024,2,1024,","{0,1024,4,1024,",False),
                ("graph.inc","{1,1,1,1,","{1,1,1,0,",False),
                ("graph.inc","{1,1,1,1,","{1,1,broken,1,",False)]:
            check(old in originals[key],"fixture")
            for f,text in originals.items():
                (dest/f).write_text(text.replace(old,new,1) if f==key else text)
            try:
                body(dest,tile,True,False)
            except ValueError as e:
                print("rejected",key,str(e))
                continue
            raise ValueError("accepted invalid lowering")
    print("PASS 3 identical emitted sources and 7 negative lowering cases")


if __name__=="__main__":
    main()
