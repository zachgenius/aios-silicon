"""Run the exported M3 Max image. One GPU submission per request."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from tokenizers import Tokenizer
from generation import generate, prompt_ids, result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("prompt",nargs="?")
    cli.add_argument("--tokens",type=int,default=32)
    cli.add_argument("--chat",action="store_true")
    args = cli.parse_args()
    root = Path(__file__).resolve().parent
    index = json.loads((root/"stream.json").read_text())
    for name,sha in index["files"].items():
        with (root/name).open("rb") as f:
            if file_digest(f,"sha256").hexdigest()!=sha:
                raise ValueError("changed file "+name)
    t = Tokenizer.from_file(str(root/"tokenizer.json"))
    requests = [args.prompt] if args.prompt is not None else sys.stdin
    proc = None
    try:
        for i,text in enumerate(requests):
            ids = prompt_ids(t,text if args.prompt is not None else text.rstrip("\n"),args.chat,args.tokens)
            if i%64==0:
                if proc:
                    close(proc)
                proc = subprocess.Popen([root/"window","single"],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
            start = perf_counter()
            out = result(t,generate(proc,ids,args.tokens))
            print(f"input={len(ids)} evaluated={args.tokens} stop={out['stop']} "
                  f"submissions=1 wall_ms={(perf_counter()-start)*1000:.3f}",file=sys.stderr)
            if args.prompt is not None:
                print(out["text"])
            else:
                print(json.dumps(out),flush=True)
        if proc:
            close(proc)
    finally:
        if proc and proc.poll() is None:
            proc.kill()
            proc.wait()


def close(proc):
    proc.stdin.close()
    if proc.wait(timeout=30) or proc.stdout.read():
        raise RuntimeError("unexpected worker exit")


if __name__=="__main__":
    main()
