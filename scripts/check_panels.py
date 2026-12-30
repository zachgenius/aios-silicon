"""Test bounded scratch layouts by relinking trusted v0.9 Linux packages."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from check_attention import run, panel, metadata, require

ROOT = Path(__file__).resolve().parents[1]/"experiments"
INJECT = """
                if constexpr(!fp16 && K%512==0 && __is_same(Bias,NoBias)){
                    if(active==32){
                        uint row=group*matrixRows;
                        for(;row+matrixRows<=finish;row+=matrixRows)
                            panel_trial<K,matrixRows,512,PACK>(x,weights+size_t(row)*K,y+row);
                        for(;row<finish;row++)for(uint t=0;t<active;t++)
                            y[t*stride+row]=dot<K,false>(x+t*stride,weights+size_t(row)*K);
                        return;
                    }
                }
"""


def measure(pkg, rounds):
    info = metadata(pkg)
    require("projection" not in info and info["attention"]=="fused" and info["prompt_tile"]==32 and info["capacity"]==2048,
            "requires a trusted fused Linux package")
    cases = panel(2048)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        bm = work/"baremetal"
        for part,files in (("baremetal",["native.sh","x86.hpp","team.hpp","host.cpp","attention.hpp","panel_trial.hpp"]),
                           ("freestanding",["guest.cpp","request.h"])):
            (work/part).mkdir()
            for name in files:
                shutil.copy2(ROOT/part/name,work/part/name)
        src = (ROOT/"baremetal/tile.hpp").read_text()
        mark = "                uint t=0;"
        require(src.count(mark)==1,"unexpected tile implementation")
        builds = {"control":pkg}
        for mode in ("compact","expanded"):
            folder = work/mode
            folder.mkdir()
            for name in ("guest.json","layout.h","program.inc","data.bin"):
                (folder/name).symlink_to((pkg/name).resolve())
            code = '#include "panel_trial.hpp"\n'+src.replace(mark,INJECT.replace("PACK",str(mode=="expanded").lower())+mark)
            (bm/"tile.hpp").write_text(code)
            subprocess.run([bm/"native.sh",folder,folder/"native","avx512f"],check=True)
            builds[mode]=folder
        samples = {name:[] for name in builds}
        expected = None
        for r in range(rounds):
            for label in (list(builds)[::-1] if r%2 else builds):
                digests,us = run(builds[label],info,cases,4)
                if expected is None:
                    expected = digests
                require(expected==digests,"changed response "+label)
                samples[label].append(us)
                print("checked",label,us,flush=True)
        print(json.dumps(dict(cases=cases,program=info["program"],sha256=expected,samples_us=samples)))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("package",type=Path)
    cli.add_argument("--rounds",type=int,default=2,choices=(1,2,4))
    args = cli.parse_args()
    measure(args.package,args.rounds)
