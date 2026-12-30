"""Audit new prompts on a trusted E439 image without changing its files."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer

from capture import load
from checked_holdout import digest
from checked_state import verify_steps
from compile_checked import dependencies
from ir import check


@torch.no_grad()
def review(source,image):
    report=json.loads((image/"verification.json").read_text())
    for name,sha in report["checkpoint"].items():
        check(digest(source/name)==sha,"checkpoint changed")
    file=Path(__file__).with_name("phase2_holdout.txt")
    tokenizer=Tokenizer.from_file(str(source/"tokenizer.json"))
    tokens=[tokenizer.encode(s,add_special_tokens=False).ids for s in file.read_text().splitlines()]
    check(len(tokens)==2 and 0<len(tokens[0])<len(tokens[1])<=6,"holdout lengths")
    print("unseen",digest(file),"tokenizer",digest(source/"tokenizer.json"),"tokens",tokens)
    print("unchanged executable",digest(image/"run"),"sample",digest(image/"sample.bin"))
    samples=[dict(input_ids=torch.tensor([ids])) for ids in tokens]
    torch.set_num_threads(2)
    model=load(source,"auto")
    with TemporaryDirectory(dir=image.parent) as temp:
        root=Path(temp)
        # Link only read-only inputs. The temporary audit binary and sample
        # have private paths. The published run and archives are reused.
        for path in image.iterdir():
            if path.name in ("run","graph.inc","manifest.json","memory.json","data.bin") or path.suffix in (".metallib",".archive"):
                os.link(path,root/path.name)
        fresh=verify_steps(root,model,samples,dependencies(root/"run"),fill_context=True,contract="incremental")
        check(fresh["request_sha256"]!=report["request_sha256"],"duplicate verification sample")
        check(digest(image/"sample.bin")==report["request_sha256"],"overwrote published sample")
        print("PASS new prompt IDs",fresh["continuations"],"score digests",fresh["score_sha256"])


if __name__=="__main__":
    review(Path(sys.argv[1]),Path(sys.argv[2]))
