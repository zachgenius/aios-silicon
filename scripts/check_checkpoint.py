"""Compare a linked Apple package against uncached full-prefix inference."""
from pathlib import Path
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
EXP = Path(__file__).resolve().parents[1]/"experiments"
sys.path[:0] = [str(EXP/p) for p in ("freestanding","graph")]
import numpy as np
import torch
from build import check
from capture import load
from run_typed import Image
from survey import sources


@torch.no_grad()
def compare(source, pkg):
    torch.set_num_threads(2)
    image = Image(pkg)
    check(image.source == sources(source), "checkpoint hashes")
    model = load(source, "causal-lm")
    previous = None
    for prompt in ("The capital of Italy is", "One day", "The capital of Italy is"):
        ids = image.encode(prompt)
        output, row = image.request(ids, 4)
        expected = []
        for _ in range(4):
            scores = model(input_ids=torch.tensor([ids+expected]), use_cache=False).logits[0,-1].numpy()
            expected.append(int(scores.argmax()))
        error = np.frombuffer(row,"<f4") - scores
        relative = np.linalg.norm(error)/np.linalg.norm(scores)
        print(source.name, repr(prompt), output, "expected", expected, "peak", abs(error).max(), "relative", relative)
        check(output == expected and relative < 1e-4, "greedy or final logits differ")
        if previous is None:
            previous = (ids, output, row)
            check(image.request(ids, 4, output[0])[0] == output[:1], "EOS")
        elif ids == previous[0]:
            check((ids, output, row) == previous, "request isolation")
    print("PASS full prefix, final scores, EOS and repeat")


if __name__ == "__main__":
    compare(*(Path(x) for x in sys.argv[1:]))
