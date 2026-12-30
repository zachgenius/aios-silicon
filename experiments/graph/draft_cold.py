"""E366 follow-up. Separate single-query submissions after full-vocabulary reads."""
from pathlib import Path
from statistics import median
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from draft_test import ALL,MODES,check,invoke,load
from draft_time import price
from verify_time import report


def query(c,j,m,width):
    # Use only the committed prefix and one recorded predictor state.
    ids = c["ids"]+c["goal"][:j+1]
    pos = sum(4*(1+len(c["ids"])+i+1+width) for i in range(j))
    packet = c["wire"][pos:pos+4*(1+len(ids)+width)]
    check(packet.startswith(struct.pack(f"<I{len(ids)}I",len(ids),*ids)),"history offset")
    return struct.pack("<II",1,m)+packet


def main():
    meta = load()
    held = [c for c in meta["cases"] if c["panel"]=="held"]
    trials = [[] for _ in MODES]
    ratios = [[] for _ in MODES[:-1]]
    for block in range(2):
        rows = []
        for rep in range(6):
            for i in range(ALL-1):
                m = (i+rep+block)%(ALL-1)
                c = held[(5*rep+i+3*block)%len(held)]
                j = (13*rep+i+7*block)%32
                # Read all weights immediately before the smaller head.
                # This pressures caches without assuming guaranteed eviction.
                rows.extend([(c,j,ALL-1),(c,j,m)])
        lines = invoke(b"".join(query(c,j,m,meta["shape"][1]) for c,j,m in rows))
        for idx,((c,j,m),line) in enumerate(zip(rows,lines,strict=True)):
            ms,pick = line.split()
            ms = float(ms)
            check(ms>0 and int(pick)==c["picks"][m][j],"one-query result")
            if idx<2*(ALL-1):
                continue
            trials[m].append(ms)
            if m!=ALL-1:
                ratios[m].append(trials[-1][-1]/ms)
                print(c["name"],j,"mode",m,"full and reduced ms",trials[-1][-1],ms)
    for mode,t in zip(MODES,trials,strict=True):
        report("single query ms "+str(mode),t)
    for mode,t in zip(MODES[:-1],ratios,strict=True):
        report("paired full/reduced "+str(mode),t)
    for m in range(ALL):
        price("held",held,m,median(trials[m]))
    print("PASS 100 single-query timings, 20 warmups excluded. Full read precedes each reduced read.")


if __name__=="__main__":
    main()
