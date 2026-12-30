"""Predeclared full-generation test. Keep engine times distinct from the client."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from stream_bench import compare, load_monitor
from long_bench import build_controls
from ir import check
from reason import digest, verify
import json


def fresh(t):
    text = "".join(f"Log {i}: the library acquired {i*13%97} new books and returned {i*9%101} volumes.\n"
                   for i in range(280))
    context = t.encode(text,add_special_tokens=False).ids
    suffix = t.encode("\nThe capital of Spain is",add_special_tokens=False).ids
    data = []
    for n in (32,128,512,4096):
        ids = context[:n-len(suffix)]+suffix
        check(len(ids)==n,"new fixture")
        data.append(("fresh"+str(n),ids,32))
    return data


if __name__=="__main__":
    image,candidate = (Path(x).resolve() for x in sys.argv[1:3])
    tok = verify(image)
    index = candidate/"stream.json"
    check(digest(index)=="f52296234f7e5ead9bf8cd15a2c6f95d93c164f461f47bea73b4abae736a56fe","verified E520 image")
    for name,sha in json.loads(index.read_text())["files"].items():
        check(digest(candidate/name)==sha,"changed "+name)
    with TemporaryDirectory(dir="build/capture") as where:
        tmp = Path(where).resolve()
        build_controls(tmp)
        cases = fresh(tok)
        commands = dict(original=[image/"window","generate"],old_single=[image/"window","single"],
                        llama=[tmp/"default"],split=[candidate/"window","generate"],
                        new_single=[candidate/"window","single"])
        with load_monitor():
            compare(commands,cases,orders=2)
