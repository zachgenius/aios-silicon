"""Paired KVM prefill comparison, using the guest timer inside each request."""
import argparse
import json
from pathlib import Path
import statistics

from check_source_capture import metadata,require
from session_vm import Session,command

ROOT=Path(__file__).resolve().parents[1]


def measure(control,candidate,reverse):
    panel=json.loads((ROOT/"results/2026-12-28-e596-602.json").read_text())
    meta=metadata(control)
    trial=metadata(candidate)
    require(meta["source"]["model.safetensors"]==panel["safetensors"] and meta["capacity"]==128
            and meta["prompt_tile"] in (4,8) and meta["files"]["data.bin"]==trial["files"]["data.bin"]
            and all(meta[k]==trial[k] for k in ("source","capacity","vocab")),"different inputs")
    cases=[([1+(i*331+650)%30000 for i in range(n)],limit)
           for n,limit in [(1,8),(2,1),(3,1),(4,1),(7,1),(8,1),(16,1),(32,1)]]
    cases.extend((p,8) for p in panel["inputs"])
    samples={"control":[],"candidate":[]}
    expected=None
    a,b=("candidate","control") if reverse else ("control","candidate")
    for label in (a,b,b,a):
        pkg=control if label=="control" else candidate
        cmd=command(pkg/"vm/disk.img",pkg/"data.bin",4,accel="kvm",cpu="host")
        with Session(cmd) as vm:
            vm.start(4)
            vm.request(*cases[3])
            for _ in range(2):
                rows=[vm.request(ids,n) for ids,n in cases]
                data=[(r["ids"],r["checksum"]) for r in rows]
                if expected is None:
                    expected=data
                require(data==expected and [r["ids"] for r in rows[-3:]]==panel["repeat_four"]["ids"],
                        "IDs or terminal checksum")
                times=[r["ticks"] for r in rows]
                samples[label].append(times[:-3]+[sum(times[-3:])])
            eos=panel["repeat_four"]["ids"][0][0]
            require(vm.request(panel["inputs"][0],8,eos)["ids"]==[eos],"EOS")
            require(b"AIOS REJECT" in vm.send("1 65 4294967295 1234"),"output cap")
            vm.request(panel["inputs"][1],64,cancel=True)
            repeat=vm.request(*cases[0])
            require((repeat["ids"],repeat["checksum"])==expected[0],"replay")
            vm.finish()
        print("checked",label,flush=True)
    medians={k:list(map(statistics.median,zip(*v))) for k,v in samples.items()}
    print(json.dumps(dict(cores=4,first=a,control_tile=meta["prompt_tile"],candidate_tile=trial["prompt_tile"],cases=["1+8","2+1","3+1",
         "4+1","7+1","8+1","16+1","32+1","E600"],samples_ticks=samples,median_ticks=medians,
         ids_and_checksums=True,eos=True,output_cap=True,cancel=True,replay=True)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("control",type=Path)
    cli.add_argument("candidate",type=Path)
    cli.add_argument("--reverse",action="store_true")
    args=cli.parse_args()
    measure(args.control,args.candidate,args.reverse)
