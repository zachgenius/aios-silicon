"""Link an isolated timing worker using the unchanged E405 width tables."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_width_link import ROOT,check,digest,link,verify


def proof():
    data=json.loads((ROOT/"branch_width_verified.json").read_text())
    check(data["base"]==verify() and all(digest(ROOT/f)==h for f,h in data["workers"].items()),"width drift")
    return digest(ROOT/"branch_width_verified.json")


if __name__=="__main__":
    print("proof",proof())
    for audit in (False,True):
        link(ROOT,scheduled=True,tile=True,sequence=True,step=True,fork=True,rank=True,
             sibling="branch_width",audit=audit,dump=audit,branch_meter=True)
    print("PASS branch meters linked")
