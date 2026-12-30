"""Check the local text example without treating a busy desktop as a benchmark."""
import json
from pathlib import Path
import sys
from tokenizers import Tokenizer
from ir import check
from test_batch import request
from test_replay import replies


def verify(image):
    meta=json.loads((image/"manifest.json").read_text())
    check(meta["optimization"]=="indexed" and meta["step"]["capacity"]==16 and
          meta["prefill"]["width"]==5,"expected linked indexed image")
    print("weights",meta["weights_sha256"])
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    prompt=tok.encode("The capital of Italy is").ids
    expected=tok.encode(" Rome. The capital of France is Paris. The capital of").ids
    print("prompt",prompt,"expected",expected)
    for mode in ("batch","replay"):
        rows=replies(image,mode,request(prompt)+request(prompt,eos=13))
        check(rows==[(0,expected),(1,expected[:2])],"text regression "+mode)
        print(mode,tok.decode(rows[0][1]),"stop",tok.decode(rows[1][1][:-1]))
    print("PASS text and first period stop, single replay submission per request")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
