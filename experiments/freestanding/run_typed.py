"""Raw greedy generation with a locally compiled ARM64 guest package."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from build import check,digest
from generate_guest import NONE,run


class Image:
    def __init__(self,root):
        self.root=root.resolve()
        path=self.root/"guest.json"
        self.digest=digest(path)
        meta=json.loads(path.read_text())
        self.source=meta["source"]
        self.capacity=meta["capacity"]
        self.vocab=meta["vocab"]
        check(meta["version"]==1 and 2<=self.capacity<=512 and 1<self.vocab<NONE,"image ABI")
        for name in ("launch","guest.bin","data.bin","tokenizer.json"):
            check(digest(self.root/name)==meta["files"][name],"changed "+name)
        self.tokenizer=Tokenizer.from_file(str(self.root/"tokenizer.json"))

    def encode(self,text):
        return self.tokenizer.encode(text,add_special_tokens=False).ids

    def request(self,ids,limit,eos=NONE):
        check(ids and 1<=limit<=64 and len(ids)+limit-1<=self.capacity,"generation length")
        check(all(0<=x<self.vocab for x in ids),"token ID")
        check(eos==NONE or 0<=eos<self.vocab,"EOS")
        out,scores=run(self.root,self.root,ids,limit,eos,vocab=self.vocab)
        check(0<len(out)<=limit and all(x<self.vocab for x in out) and
              (len(out)==limit or out[-1]==eos) and eos not in out[:-1],"feedback")
        return out,scores


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image",type=Path)
    cli.add_argument("prompt")
    cli.add_argument("--tokens",type=int,default=8)
    cli.add_argument("--eos",type=int,default=NONE)
    args=cli.parse_args()
    image=Image(args.image)
    out,_=image.request(image.encode(args.prompt),args.tokens,args.eos)
    print(image.tokenizer.decode(out,skip_special_tokens=False))
