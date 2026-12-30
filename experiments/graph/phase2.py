"""Run the frozen two-stream Phase 2 checks from an original local checkpoint."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer

from checked_holdout import digest
from compile_checked import compile_checked
from ir import check


def gate(source,dest,contract,*,autonomous=False,capacity=8,ordered_simd=False,compact=False):
    file=Path(__file__).with_name("phase2.txt")
    tokenizer=Tokenizer.from_file(str(source/"tokenizer.json"))
    print("prompts",digest(file),"tokenizer",digest(source/"tokenizer.json"))
    tokens=[tokenizer.encode(text,add_special_tokens=False).ids for text in file.read_text().splitlines()]
    check(len(tokens)==2 and 0<len(tokens[0])<len(tokens[1])<=6,"unequal prompts with multiple feedback steps")
    print("token IDs",tokens)
    check(not dest.exists(),"destination exists")
    with TemporaryDirectory(dir="build/capture") as tmp:
        paths=[Path(tmp)/f"{i}.npz" for i in range(2)]
        for path,ids in zip(paths,tokens,strict=True):
            np.savez(path,input_ids=np.array([ids],dtype=np.int64))
        try:
            compile_checked(source,dest,paths,refined=True,context=capacity,single_row=True,
                            position_tables=True,short_attention=True,fill_context=True,
                            cache_contract=contract,autonomous=autonomous,ordered_simd=ordered_simd,compact=compact)
        except Exception:
            check(not dest.exists(),"rejected image published")
            print("rejected, destination absent")
            raise


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("destination",type=Path)
    cli.add_argument("contract",choices=("strict","incremental"))
    cli.add_argument("--autonomous",action="store_true")
    cli.add_argument("--compact",action="store_true")
    cli.add_argument("--ordered-simd",action="store_true")
    cli.add_argument("--capacity",type=int,choices=(8,16),default=8)
    args=cli.parse_args()
    gate(args.source,args.destination,args.contract,autonomous=args.autonomous,capacity=args.capacity,ordered_simd=args.ordered_simd,compact=args.compact)
