"""Link width-specific E401 executables alongside the validated E400 controls."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from depth_check import inputs,pins
from phase_build import link
from fork_client import ROOT,check


if __name__=="__main__":
    inputs()
    check(pins()==json.loads((ROOT/"depth_verified.json").read_text())["pins"],"E400 drift")
    for dump in (False,True):
        link(ROOT,scheduled=True,tile=True,sequence=True,step=True,fork=True,rank=True,
             sibling="lean",audit=dump,dump=dump)
    print("PASS standalone single-bank workers")
