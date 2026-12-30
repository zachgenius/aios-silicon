"""Encode a raw prompt or decode the guest's serial token IDs on the host."""
import argparse,hashlib,json,re,struct
from pathlib import Path
from tokenizers import Tokenizer
from hardware import need

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package',type=Path)
    task=parser.add_mutually_exclusive_group(required=True)
    task.add_argument('--prompt')
    task.add_argument('--uart',type=Path)
    output=parser.add_mutually_exclusive_group()
    output.add_argument('--out',type=Path)
    output.add_argument('--line',action='store_true',help='print a serial request for com1.py')
    parser.add_argument('--tokens',type=int,default=8)
    parser.add_argument('--eos',type=int)
    args=parser.parse_args()
    meta=json.loads((args.package/'guest.json').read_text())
    raw=(args.package/'tokenizer.json').read_bytes()
    need(hashlib.sha256(raw).hexdigest()==meta['source']['tokenizer.json'],'tokenizer')
    tok=Tokenizer.from_str(raw.decode())
    if args.uart:
        line=re.search(rb'AIOS IDS([ 0-9]+)\r?\n',args.uart.read_bytes())
        need(line,'no token response')
        ids=list(map(int,line[1].split()))
        need(1<=len(ids)<=64 and max(ids)<meta['vocab'],'invalid output')
        print(tok.decode(ids,skip_special_tokens=False))
        return
    ids=tok.encode(args.prompt,add_special_tokens=False).ids
    need((args.out or args.line) and 1<=args.tokens<=64 and ids and len(ids)+args.tokens-1<=meta['capacity']<=512,'length or path')
    need(max(ids)<meta['vocab'] and (args.eos is None or 0<=args.eos<meta['vocab']),'token range')
    values=[len(ids),args.tokens,0xffffffff if args.eos is None else args.eos,0,0,*ids]
    if args.line:
        print(*values[:3],*ids)
        return
    with args.out.open('xb') as f:
        f.write(struct.pack('<581I',*values,*([0]*(581-len(values)))))

if __name__=='__main__':
    main()
