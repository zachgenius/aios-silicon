"""Run one raw greedy request on the pinned, freestanding ARM64 image."""
from pathlib import Path
import struct
import subprocess
import sys
import argparse
from tokenizers import Tokenizer
from build import check,digest,SOURCE

PACK=struct.Struct("<581I")
NONE=0xffffffff


def run(root,compiler,ids,count,eos=NONE,status=0,*,vocab=151936):
    words=[len(ids),count,eos,0,0,*ids]
    p=subprocess.run([root/"launch",root/"guest.bin",compiler/"data.bin"],
                     input=PACK.pack(*words,*([0]*(581-len(words)))),stdout=subprocess.PIPE,
                     check=True,timeout=125)
    row=PACK.unpack_from(p.stdout)
    check(row[4]==status and row[3]<=64,"guest status")
    out=list(row[517:517+row[3]])
    scores=p.stdout[PACK.size:]
    check(len(scores)==(0 if status else vocab*4),"logit size")
    if status:
        check(not out,"rejected request returned tokens")
    return out,scores


DIRECT="dd5d6c82ed53e9e8bc8b78363bcd3c49823cac18f3ae92f534039cc3cb5a59b1"
BASE="ecbcb9e7109f3da7f282d1014b40fedad31a88e19581300698d81f28dcb3317a"


def verify_guest(root,compiler,expected=DIRECT):
    for name,sha in (("launch","4dc924b473e435ec25451d9b4fa71436c069e16b4f734a12f26867bd1940a50f"),
                     ("guest.bin",expected)):
        check(digest(root/name)==sha,name)
    check(digest(compiler/"data.bin")=="8e6cd5257cf4b9d670cc1f08a0adcc2b2db28e33ead8c0caa6c616168f86af2f","weights")
    check(digest(SOURCE/"tokenizer.json")=="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4","tokenizer")
    return Tokenizer.from_file(str(SOURCE/"tokenizer.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guest",type=Path)
    parser.add_argument("compiler",type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--tokens",type=int,default=8)
    parser.add_argument("--eos",type=int,help="stop at one token ID, otherwise return fixed length")
    args=parser.parse_args()
    tokenizer=verify_guest(args.guest,args.compiler)
    ids=tokenizer.encode(args.prompt,add_special_tokens=False).ids
    if not ids or not 1<=args.tokens<=64 or len(ids)+args.tokens-1>512:
        parser.error("require a nonempty prompt, 1–64 tokens and at most 512 evaluated positions")
    if args.eos is not None and not 0<=args.eos<151936:
        parser.error("invalid EOS")
    out,_=run(args.guest,args.compiler,ids,args.tokens,NONE if args.eos is None else args.eos)
    print(tokenizer.decode(out,skip_special_tokens=False))
