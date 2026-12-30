"""E405. Bind the measured four-row and eight-row winners to one native program."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from depth_check import inputs,pins
from fork_client import ROOT,check,digest
from phase_build import link
from peer_check import PANEL


def verify():
    path=ROOT/"branch_matrix_verified.json"
    proof=json.loads(path.read_text())
    check(digest(PANEL)==proof["panel"] and all(digest(ROOT/name)==h for name,h in proof["proof"].items()),
          "E404 drift")
    check(pins()==json.loads((ROOT/"depth_verified.json").read_text())["pins"],"E400 drift")
    return digest(path)


if __name__=="__main__":
    inputs()
    print("E404",verify())
    for dump in (False,True):
        link(ROOT,scheduled=True,tile=True,sequence=True,step=True,fork=True,rank=True,
             sibling="branch_width",audit=dump,dump=dump)
    print("PASS linked register 4 and matrix 8")
