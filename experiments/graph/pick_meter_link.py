"""E407. Bind the verified E406 selector archives to an isolated counter build."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_meter_link import ROOT,digest,check,proof,link


def verify():
    p=ROOT/"branch_pick_verified.json"
    data=json.loads(p.read_text())
    check(data["base"]==proof() and all(digest(ROOT/f)==v for f,v in data["workers"].items()),
          "E406 drift")
    print("verified pick",digest(p))
    return {name:data["workers"][name+".archive"] for name in ("branch_pick0","branch_pick1")}


if __name__=="__main__":
    link(ROOT,scheduled=True,tile=True,sequence=True,step=True,fork=True,rank=True,
         sibling="branch_width",branch_pick=verify(),branch_meter=True)
    print("PASS parallel meter linked")
