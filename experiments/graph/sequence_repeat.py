"""Compare fixed and variable programs in one session after a noisy panel."""
from pathlib import Path
from statistics import median
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sequence_bench import panel,build,MODEL,digest,check
from hybrid_validate import references


def main():
    check(sys.flags.isolated and sys.flags.no_site,"isolated Python")
    check(digest(MODEL)=="fa49d3e10c862b249af8daed62cf22e5772b1e4f8ccd0dfeaaf70051563254b8","GGUF drift")
    build()
    streams=references()
    rows={(n,1):[(f"E336-{i}",s[:n],s[n:n+1]) for i,s in enumerate(streams)] for n in (32,64)}
    print("load",os.getloadavg())
    data=panel(("compact","matrix-scan","parallel","default"),rows,rounds=16)
    for shape,trials in data.items():
        for key in ("compact","matrix-scan","default"):
            ratio=[r["parallel"][0]/r[key][0] for r in trials]
            print(shape,"paired parallel /",key,median(ratio),"range",min(ratio),max(ratio),
                  "parallel faster",sum(x<1 for x in ratio),"of",len(ratio))
    print("load",os.getloadavg())
    print("PASS matched fixed and variable workers, every greedy ID checked")


if __name__=="__main__":
    main()
