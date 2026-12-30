"""Recheck the archived E719/E725 KVM pair on a different AVX-512F CPU."""
import argparse
import json
from pathlib import Path

from check_attention_kvm import run_pair, sha
from compare import metadata, require

RECORD=Path(__file__).resolve().parents[1]/"results"/"2026-12-30-e720-725.json"


def measure(control,trial,firmware):
    # The original comparison inverted every stripe. Pin both resulting
    # layouts, engines and disks so a replay host needs no compiler or NumPy.
    packages=[control,trial]
    records=json.loads(RECORD.read_text())["models"]
    disks=[sha(pkg/"vm/disk.img") for pkg in packages]
    matches=[m for m in records if m["kvm"]["disks"]==disks]
    require(len(matches)==1,"expected archived images")
    ref=matches[0]["kvm"]
    for j,pkg in enumerate(packages):
        info=metadata(pkg)
        require(info["files"]["data.bin"]==ref["layouts"][j]
                and sha(pkg/"vm/engine.o")==ref["engines"][j]
                and info["projection"]==ref["projections"][j]
                and info["capacity"]==ref["capacity"],"archived guest mismatch")
    details={k:ref[k] for k in ("engines","layouts","projections","peak","normalization","prefill")}
    run_pair(*packages,firmware,ref["memory_mib"],ref["capacity"],disks,
             ref["weights"],ref["modes"],details,reverse=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("control",type=Path)
    parser.add_argument("trial",type=Path)
    parser.add_argument("--firmware",type=Path)
    a=parser.parse_args()
    measure(a.control,a.trial,a.firmware)
