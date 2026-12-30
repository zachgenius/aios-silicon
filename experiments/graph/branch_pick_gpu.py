"""Run synthetic tie and error cases with the E406 archives."""
from pathlib import Path
import json
import re
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_meter_link import proof,ROOT,digest,check


if __name__=="__main__":
    picked=json.loads((ROOT/"branch_pick_verified.json").read_text())
    check(picked["base"]==proof() and all(digest(ROOT/f)==h for f,h in picked["workers"].items()),"pick drift")
    pitch=re.search(r"pitch=(\d+),",(ROOT/"depth.inc").read_text())[1]
    path=ROOT/"branch_pick_gpu"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-framework","Metal",
                    "-framework","Foundation",Path(__file__).with_suffix(".mm"),"-o",path],check=True,timeout=90)
    subprocess.run([path,ROOT,pitch],check=True,timeout=60)
