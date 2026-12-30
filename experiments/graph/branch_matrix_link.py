"""Link opt-in E404 workers without modifying any E400 archive."""
from pathlib import Path
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
from depth_check import inputs,pins
from phase_build import link
from fork_client import ROOT,check

MODES=("branch_mm","branch_reg")


if __name__=="__main__":
    inputs()
    check(pins()==json.loads((ROOT/"depth_verified.json").read_text())["pins"],"E400 drift")
    for mode in MODES:
        for dump in (False,True):
            link(ROOT,scheduled=True,tile=True,sequence=True,step=True,fork=True,rank=True,
                 sibling=mode,audit=dump,dump=dump)
    print("PASS standalone matrix and register workers")
