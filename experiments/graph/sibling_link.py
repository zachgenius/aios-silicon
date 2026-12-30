"""Link the two E399 workers without replacing E398."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_build import image,link
from rank_check import cases,pins
import json

if __name__=="__main__":
    root=image("narrow")
    cases()
    if json.loads((root/"rank_verified.json").read_text())!=pins():
        raise ValueError("E398 drift")
    for mode in ("shared","separate"):
        for dump in (False,True):
            link(root,scheduled=True,tile=True,sequence=True,step=True,fork=True,rank=True,
                 sibling=mode,audit=dump,dump=dump)
    print("PASS standalone shared and independent projection workers")
