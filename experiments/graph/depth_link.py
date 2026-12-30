"""E400. Link grouped multi-step workers alongside the unchanged controls."""
from pathlib import Path
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sibling_check import panel,hashes,ROOT,check
from phase_build import link


if __name__=="__main__":
    panel()
    check(hashes()==json.loads((ROOT/"sibling_verified.json").read_text())["hashes"],"E399 drift")
    for dump in (False,True):
        link(ROOT,scheduled=True,tile=True,sequence=True,step=True,fork=True,rank=True,
             sibling="depth",audit=dump,dump=dump)
    print("PASS standalone grouped multi-step workers")
