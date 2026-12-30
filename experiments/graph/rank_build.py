"""Compile a native two-pass top-k selector beside the unchanged fork program."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"isa"))
from phase_build import link,image,digest
from causal_pack import compile_one,save


if __name__=="__main__":
    root=image("narrow")
    save(root,"fork_rank",compile_one(Path(__file__).with_name("fork_rank.metal").read_text()))
    print("rank",digest(root/"fork_rank.archive"))
    for dump in (False,True):
        link(root,scheduled=True,tile=True,sequence=True,step=True,
             fork=True,rank=True,audit=dump,dump=dump)
    print("PASS compiled two-stage selection and source-free workers")
