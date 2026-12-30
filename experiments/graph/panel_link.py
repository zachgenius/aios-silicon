"""E408. Exact bit-preserving secondary layout for the internal eight-row products."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from panel_probe import ROOT,table,digest,check,verify
from branch_meter_link import link


def pack(a):
    rows,k=a.shape
    check(rows%8==0 and k%128==0 and a.dtype.str=="<u2","panel shape")
    return a.reshape(rows//8,8,k).transpose(0,2,1).copy()


def main():
    import numpy as np
    picks=verify()
    pins=json.loads((ROOT/"panel_probe.json").read_text())
    check(all(digest(ROOT/name)==h for name,h in pins.items()),"panel probe drift")
    _,ops=table()
    weights=np.memmap(ROOT/"data.bin",dtype="<u2",mode="r")
    offsets=[]
    sources=[]
    image=ROOT/"panel.bin"
    with image.with_suffix(".tmp").open("wb") as out:
        for rows,k,off,j in ops:
            check(off%2==0 and out.tell()%256==0 and j<3,"alignment")
            a=weights[off//2:off//2+rows*k].reshape(rows,k)
            x=pack(a)
            check(np.array_equal(a,x.transpose(0,2,1).reshape(rows,k)),"panel roundtrip")
            offsets.append(out.tell())
            sources.append(off)
            x.tofile(out)
    image.with_suffix(".tmp").replace(image)
    size=image.stat().st_size
    arrays=lambda values:",".join(map(str,values))
    header=ROOT/"panel_image.inc"
    header.write_text(f"""constexpr size_t panelBytes={size},panelUnits=3;
constexpr char panelDigest[]="{digest(image)}";
constexpr size_t panelOffsets[]={{{arrays(offsets)}}};
constexpr size_t panelSources[]={{{arrays(sources)}}};
""")
    print("layout",len(ops),"bytes",size,"digest",digest(image),"header",digest(header))
    panels={f"panel{j}":pins[f"panel{j}.archive"] for j in range(3)}
    for dump in (False,True):
        link(ROOT,scheduled=True,tile=True,sequence=True,step=True,fork=True,rank=True,
             sibling="branch_width",audit=dump,dump=dump,branch_pick=picks,branch_panel=panels)
    print("PASS standalone panel workers")


if __name__=="__main__":
    main()
