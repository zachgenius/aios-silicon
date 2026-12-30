"""E402. Append one gated-range command to the verified E401 program."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"isa"))
from phase_build import link,digest
from causal_pack import compile_one,save
from halt_panel import controls,ROOT


if __name__=="__main__":
    controls()
    save(ROOT,"halt",compile_one(Path(__file__).with_name("halt.metal").read_text(),indirect=True))
    print("gate",digest(ROOT/"halt.archive"),digest(ROOT/"halt.metallib"))
    for dump in (False,True):
        link(ROOT,scheduled=True,tile=True,sequence=True,step=True,fork=True,rank=True,
             sibling="halt",audit=dump,dump=dump)
    print("PASS native GPU range gate and audit worker")
