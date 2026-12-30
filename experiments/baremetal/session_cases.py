"""E575 paired tests on the same two resident Qwen3 images."""
import argparse,hashlib,json,time
from pathlib import Path
from hardware import need
from ask import run_session

PROMPTS={
    'story':'The last passenger to leave the ferry set a small blue box on the pier and',
    'math':'A rectangular orchard has 17 rows of 13 trees. If 19 trees die, how many trees remain?',
    'code':'def merge_sorted(left, right):\n    """Merge two sorted lists without sorting again."""\n',
    'zh':'请用简单的语言解释一下，为什么冬天的白天比夏天短？',
    'es':'Describe cómo preparar una sopa de verduras con ingredientes de temporada.',
    'ar':'اشرح كيف تتشكل قطرات الندى على أوراق الشجر عند الفجر.',
}
LIMITS=(4,8,24,64)
CYCLE=('base','defer','defer','base')
GROUP=('story24','code24','zh24','math24')
TOKENIZER='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'


def fixtures(tokenizer):
    from tokenizers import Tokenizer
    raw=tokenizer.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==TOKENIZER,'original Qwen3 tokenizer')
    tok=Tokenizer.from_str(raw.decode())
    def encode(s):
        return tok.encode(s,add_special_tokens=False).ids
    rows={}
    def add(name,ids,limit):
        need(ids and len(ids)+limit-1<=512 and max(ids)<151936 and 1<=limit<=64,'bounds')
        rows[name]=' '.join(map(str,[len(ids),limit,4294967295,*ids]))
    add('warm',[21,17,12,22],5)
    # Rotate lengths to avoid keeping the longest outputs together.
    for j in range(4):
        for i,(name,text) in enumerate(PROMPTS.items()):
            limit=LIMITS[(j+i)%4]
            add(name+str(limit),encode(text),limit)
    notes=encode(''.join(f'Entry {i}. The north station recorded {11+i%9} mm of rain on day {i}. '
                          for i in range(1,41)))
    query=encode('\nHow much rain fell on day three at the north station?')
    for size in (128,384):
        for limit in (8,64):
            add(f'ctx{size}_{limit}',notes[:size-len(query)]+query,limit)
    return rows


def schedule(rows,stage):
    if stage=='length':
        names=list(rows)[1:]
        for i,mode in enumerate(CYCLE):
            yield f'{mode}-{i}',mode,['warm']+(names if i<2 else names[::-1])
    elif stage=='sessions':
        for mode in ('base','defer'):
            single=[(f'{mode}-one-{k}',mode,[k]) for k in GROUP]
            group=[(f'{mode}-four',mode,list(GROUP))]
            yield from (single+group if mode=='base' else group+single)
    else:
        raise ValueError(stage)


def run(args):
    rows=fixtures(args.tokenizer)
    folder=args.folder
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'cases.json'
    if path.exists():
        need(json.loads(path.read_text())==rows,'different fixtures')
    else:
        with path.open('x') as f:
            json.dump(rows,f,ensure_ascii=False,indent=2)
    for key,mode,names in schedule(rows,args.stage):
        path=folder/(key+'.log')
        need(not path.exists(),'existing log '+key)
        start=time.monotonic_ns()
        capture=run_session(args.ssh,args.vmid,[rows[k] for k in names],
                            defer_head=mode=='defer',profile=True)
        us=(time.monotonic_ns()-start)//1000
        with path.open('x') as f:
            f.write(capture+f'SESSION_US {us}\n')
        need(capture.count('AIOS IDS ')==len(names) and capture.endswith('AIOS DONE\n'),'incomplete session')
        print(key,len(names),'requests',us,'us',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tokenizer',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('stage',choices=('length','sessions'))
    cli.add_argument('--ssh',required=True)
    cli.add_argument('--vmid',type=int,required=True)
    run(cli.parse_args())
