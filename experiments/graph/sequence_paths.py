from pathlib import Path

KEYS=("panel-steps","panel-scan","matrix-steps","matrix-scan")


LIVE=("flex","parallel")


INITIAL=("ordered","column","merged")
SMALL=("shared","tiled")
WIDE=("narrow","spread")
SHORT=SMALL+WIDE
STEPS=INITIAL+("chain",)+SHORT


def short_hits(lengths):
    bins=[0]*7
    for n in lengths:
        if not 1<=n<=64:
            raise ValueError("length")
        bins[(n-1).bit_length()]+=1
    return "short_hits="+",".join(map(str,bins[:5])),f"sequence_hits={bins[5]},{bins[6]}"


def image(key):
    if key=="paired":
        return Path(Path("build/capture/paired-image").read_text().strip())/key
    if key in WIDE:
        return Path(Path("build/capture/short-wide").read_text().strip())/key
    if key in SMALL:
        return Path(Path("build/capture/short-image").read_text().strip())/key
    if key=="chain":
        return Path(Path("build/capture/step-chain").read_text().strip())/key
    if key in INITIAL:
        return Path(Path("build/capture/step-image").read_text().strip())/key
    if key in LIVE:
        return Path(Path("build/capture/sequence-live").read_text().strip())/key
    if key not in KEYS:
        raise ValueError("unknown sequence variant")
    return Path(Path("build/capture/sequence-image").read_text().strip())/key
