"""Verify a complete 449 + 64 - 1 position tape against the source checkpoint."""
from pathlib import Path
import argparse,os,subprocess,sys
from compare import ABI,metadata,require

def request(pkg):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(pkg/'tokenizer.json'))
    def encode(s):
        return tok.encode(s,add_special_tokens=False).ids
    text=''.join(f'Record {j}: {j*5%37} red, {j*2%13} blue.\n' for j in range(80))
    suffix=encode('\nThe capital of France is')
    ids=encode(text)[:449-len(suffix)]+suffix
    require(len(ids)==449,'edge prompt')
    return ABI.pack(449,64,0xffffffff,0,0,*ids,*([0]*(581-454)))

def run(pkg,exe,path):
    meta=metadata(pkg)
    require(meta['capacity']==512 and meta.get('parallel_rows'),'parallel capacity')
    raw=path.with_suffix('.req').read_bytes()
    require(ABI.unpack(raw)[:2]==(449,64),'request')
    results=[]
    for count in (1,2):
        p=subprocess.run([exe,pkg/'data.bin'],input=raw,capture_output=True,check=True,
                         timeout=300,env=dict(os.environ,AIOS_THREADS=str(count)))
        require(len(p.stdout)==ABI.size+4*meta['vocab'] and
                ABI.unpack_from(p.stdout)[3:5]==(64,0),'response')
        results.append(p.stdout)
        print(pkg.name,count,'threads, 512 positions, host us',int(p.stderr),flush=True)
    require(results[0]==results[1],'edge worker disagreement')
    path.with_suffix('.out').write_bytes(results[0])

def verify(pkg,path,source):
    import torch
    import numpy as np
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'freestanding'))
    from survey import sources
    from capture import load
    meta=metadata(pkg)
    require(meta['source']==sources(source),'checkpoint')
    raw=path.with_suffix('.out').read_bytes()
    r=ABI.unpack_from(raw)
    require(r[:5]==(449,64,0xffffffff,64,0) and r[5:517]==ABI.unpack(request(pkg))[5:517],'prompt')
    out=r[517:581]
    torch.set_num_threads(4)
    with torch.no_grad():
        model=load(source,'causal-lm')
        tokens=torch.tensor([r[5:454]+out[:-1]])
        scores=model(input_ids=tokens,use_cache=False).logits[0,-64:].float().numpy()
    actual=np.frombuffer(raw,dtype='<f4',offset=ABI.size)
    error=actual.astype(float)-scores[-1].astype(float)
    peak=float(abs(error).max())
    rms=float(np.sqrt(np.mean(error**2)))
    same=int((scores.argmax(axis=1)==out).sum())
    print(pkg.name,'512 positions, 64 outputs, matches',same,'peak',peak,'rms',rms)
    require(np.isfinite(scores).all() and same==64 and actual.argmax()==out[-1] and
            peak<.05 and rms<.01,'source disagreement')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('pkg',type=Path)
    cli.add_argument('path',type=Path)
    task=cli.add_mutually_exclusive_group(required=True)
    task.add_argument('--prepare',action='store_true')
    task.add_argument('--run',type=Path)
    task.add_argument('--verify',type=Path)
    args=cli.parse_args()
    if args.prepare:
        args.path.with_suffix('.req').write_bytes(request(args.pkg))
    elif args.run:
        run(args.pkg,args.run,args.path)
    else:
        verify(args.pkg,args.path,args.verify)
