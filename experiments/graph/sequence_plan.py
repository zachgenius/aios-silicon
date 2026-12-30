"""Discover prompt regions and check the upstream single-step and cold paths."""
import torch
from transformers import DynamicCache, StaticCache
from cache_links import discover
from hybrid_build import Forward, seeded
from hybrid_original import original
from ir import check
from sequence_ir import analyze, report
from unroll import unroll


@torch.no_grad()
def capture(model):
    cfg=model.config
    graph,_,links,_=discover(Forward(model),cfg,torch.tensor([[7]]),other=torch.tensor([[8]]),
        cache=StaticCache(config=cfg,max_cache_len=64),ordered=True,visible=cfg.num_hidden_layers+2)
    return unroll(graph,1,links),links


def challenge(g,links,order):
    column=next(r for r in order if r.kind=="column")
    window=next(r for r in order if r.kind=="window")
    other=next(r for r in order if r.kind=="column" and r!=column)
    count=0
    def reject():
        try:
            analyze(g,links)
        except ValueError as e:
            print("rejected",e)
            return 1
        raise AssertionError("unsafe rewrite accepted")
    for r,op,key in ((column,"sum","axis"),(window,"slice","start")):
        y=next(g.calls[i][2] for i in r.ops if g.calls[i][0]==op)
        prev=g.attrs[y.slot][key]
        g.attrs[y.slot][key]=0
        count+=reject()
        g.attrs[y.slot][key]=prev
    i=column.ops[0]
    op,args,y,body=g.calls[i]
    g.calls[i]=(op,(other.old,*args[1:]),y,body)
    count+=reject()
    g.calls[i]=(op,args,y,body)
    i=column.ops[-1]
    op,args,y,body=g.calls[i]
    g.calls[i]=(op,(column.new,),y,body)
    count+=reject()
    g.calls[i]=(op,args,y,body)
    check(analyze(g,links)[0]==order and count==4,"challenge restoration")


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    for load in (seeded,original):
        model=load()
        g,links=capture(model)
        print(type(model).__name__)
        order=report(g,links)
        challenge(g,links,order)
        ids=torch.randint(model.config.vocab_size,(1,32),generator=torch.Generator().manual_seed(369))
        gold=model(input_ids=ids,use_cache=False).logits.float()
        cache=DynamicCache(config=model.config)
        step=torch.cat([model(input_ids=x,cache=cache,use_cache=True).logits.float()
                        for x in ids.split(1,dim=1)],1)
        errors=(step-gold).norm(dim=-1)/gold.norm(dim=-1).clamp_min(1e-12)
        print("upstream single vs full prompt max relative L2",errors.max().item(),
              "greedy matches",(gold.argmax(-1)==step.argmax(-1)).sum().item(),"/",ids.numel())
        check(errors.max()<1e-4 and torch.equal(gold.argmax(-1),step.argmax(-1)),"source drift")
        del g,model
    print("PASS sequence discovery, malformed state rejection and source checks")


if __name__=="__main__":
    main()
