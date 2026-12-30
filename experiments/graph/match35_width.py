"""E368. Change only llama.cpp's physical batch cap for the same prompt."""
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from match35_check import workers,build,references,check,MODEL,digest
from match35_time import sample,show,report

WIDTHS = ("compact","u4","u16","default")


def main():
    build()
    check(digest(MODEL)=="fa49d3e10c862b249af8daed62cf22e5772b1e4f8ccd0dfeaaf70051563254b8","export drift")
    seqs = references()
    # At 61 the compact engine issues fifteen four-row groups and one final step.
    # At 64 three more positions use its scalar remainder path.
    rows = {n:[(f"E336-{i}",s[:n],s[n:n+1]) for i,s in enumerate(seqs)] for n in (32,61,64)}
    print("u4, u16, default = llama.cpp F16 KV with physical batch caps 4, 16, 64")
    print("columns client ms,internal ms,GPU or llama first ms,llama pick ms,llama clear ms")
    with workers(WIDTHS) as procs:
        for j,group in enumerate(rows.values()):
            sample(procs,group[0],j,WIDTHS)
        trials = {n:[] for n in rows}
        for r in range(8):
            for n in (list(rows) if (r//2+r%2)%2 else reversed(rows)):
                row = rows[n][r%2]
                data = sample(procs,row,r//2+list(rows).index(n)+r%2,WIDTHS)
                show(r,row,data)
                trials[n].append(data)
        for n,samples in trials.items():
            report(n,samples,WIDTHS)
            for a,b in (("compact","u4"),("u4","u16"),("u16","default"),("u4","default")):
                diff = [s[a][0]-s[b][0] for s in samples]
                print(n,a,"minus",b,"median ms",round(median(diff),4),
                      "range",round(min(diff),4),round(max(diff),4))
    print("PASS 3 warmups and 24 paired requests per worker, all first IDs exact")


if __name__=="__main__":
    main()
