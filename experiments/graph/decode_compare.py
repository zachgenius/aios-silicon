"""Compare the two pinned generators to both BF16 llama.cpp cache controls."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from decode_meter import verify_stream
from ir import check
from long_bench import build_controls
from reason import verify,digest
from stream_bench import compare,load_monitor
from stream_fresh import fresh


if __name__=="__main__":
    image,packed,selected=(Path(x).resolve() for x in sys.argv[1:])
    t=verify(image)
    verify_stream(packed)
    index=selected/"stream.json"
    check(digest(index)=="94034f7a0582b579debb0e6f2fd1cc982fab5212026013bbee1ed239d0ca2820","E530")
    for name,sha in json.loads(index.read_text())["files"].items():
        check(digest(selected/name)==sha,name)
    with TemporaryDirectory(dir="build/capture") as where:
        tmp=Path(where).resolve()
        build_controls(tmp)
        commands=dict(original=[packed/"window","generate"],split=[selected/"window","generate"],
                      llama=[tmp/"default"],old_single=[packed/"window","single"],
                      new_single=[selected/"window","single"],llama_f32=[tmp/"f32"])
        with load_monitor():
            compare(commands,fresh(t),orders=6,mirror=True)
