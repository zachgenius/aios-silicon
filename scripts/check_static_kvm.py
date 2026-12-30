"""Replay an independent prefix oracle or the E600 Qwen3 controls in KVM."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def verify(pkg, prefix=None):
    control = json.loads((ROOT/'results/2026-12-28-e596-602.json').read_text())
    meta = json.loads((pkg/'guest.json').read_text())
    if prefix:
        import numpy as np
        with np.load(prefix, allow_pickle=False) as ref:
            ids = ref["ids"].tolist()
            sparse = "lengths" in ref
            lengths = ref["lengths"].tolist() if sparse else list(range(1,len(ids)+1))
            logits = ref["logits"]
            n = meta.get("cache_rows")
            required = {n-1,n,n+1,2*n+1,meta["capacity"]} if sparse and n else set()
            if (json.loads(ref["source"].item()) != meta["source"] or
                    lengths != sorted(set(lengths)) or not 1 <= len(lengths) <= 31 or
                    not required <= set(lengths) or
                    not all(type(i) is int and 0<=i<meta["vocab"] for i in ids) or
                    not all(type(i) is int for i in lengths) or
                    not 1 <= lengths[0] <= lengths[-1] == len(ids) <= meta["capacity"] or
                    logits.shape != (len(lengths),meta["vocab"]) or not np.isfinite(logits).all()):
                raise ValueError("invalid prefix reference")
            rows = [ids[:i] for i in lengths]
            expected = logits.argmax(axis=1).reshape(-1,1).tolist()
        tokens = 1
    else:
        if meta["source"]["model.safetensors"] != control["safetensors"]:
            raise ValueError("wrong checkpoint")
        rows, expected = control["inputs"], control["repeat_four"]["ids"]
        tokens = control["output_tokens"]
    requests = ''.join(json.dumps(ids)+'\n' for ids in rows+[rows[0]])
    for cores in (1,2,4):
        cmd = [sys.executable,'-S',ROOT/'aios','session',pkg,'--accel','kvm',
               '--cores',str(cores),'--tokens',str(tokens),'--raw-ids']
        result = subprocess.run(cmd,input=requests,text=True,capture_output=True,timeout=900 if max(map(len,rows))>512 else 240)
        if result.returncode:
            raise RuntimeError(result.stderr[-1000:])
        if [json.loads(line) for line in result.stdout.splitlines()] != expected+[expected[0]]:
            raise ValueError(f'wrong output with {cores} cores')
        print(json.dumps(dict(cores=cores, matched=sum(map(len,expected)), replay=True)),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('package',type=Path)
    parser.add_argument("--prefix",type=Path,help="independent logit reference from check_source_capture")
    args = parser.parse_args()
    verify(args.package, args.prefix)
