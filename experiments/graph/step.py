"""Offline adapter for a bounded, dense autoregressive cache."""
import inspect
import torch
from transformers import DynamicCache
from ir import check


class StepCache(DynamicCache):
    def __init__(self,position,past):
        super().__init__()
        self.position=position
        self.past=past
        self.updated=[]

    def update(self,key_states,value_states,layer_idx,cache_kwargs=None,**kwargs):
        check(layer_idx*2==len(self.updated),"expected one cache update per layer in order")
        for x in (key_states,value_states):
            old=self.past[f"state_{len(self.updated)}"]
            self.updated.append(torch.index_copy(old,-2,self.position,x))
        return tuple(self.updated[-2:])


class Step(torch.nn.Module):
    def __init__(self,model,last_only=False):
        super().__init__()
        self.model=model
        self.cache_arg="cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        self.last_only=last_only

    def forward(self,input_ids,position,mask,**past):
        cache=StepCache(position,past)
        out=self.model(input_ids=input_ids,position_ids=position.unsqueeze(0),
                       attention_mask=mask,
                       use_cache=True,**{self.cache_arg:cache},
                       **({"cache_position":position} if self.cache_arg=="past_key_values" else {}),
                       **({"logits_to_keep":1} if self.last_only else {}))
        check(len(past)==len(cache.updated),"incomplete state transition")
        return (out.logits,*cache.updated)


def preflight(module,example):
    """Reject incompatible masks or position handling before code generation."""
    tokens=example["input_ids"]
    second=(tokens+1)%module.model.config.vocab_size
    prefix=torch.cat((tokens,second),dim=1)
    ref=module.model(input_ids=prefix,use_cache=False).logits
    state=example.copy()
    for j in range(2):
        state["input_ids"]=prefix[:,j:j+1]
        state["position"]=torch.tensor([j])
        mask=torch.zeros_like(example["mask"])
        mask[...,j+1:]=torch.finfo(mask.dtype).min
        state["mask"]=mask
        scores,*updates=module(**state)
        for i,value in enumerate(updates):
            state[f"state_{i}"]=value
        wanted=ref[:,j:j+1]
        check(scores.shape==wanted.shape and torch.isfinite(scores).all().item() and
              torch.linalg.norm(scores-wanted)<=1e-4*torch.linalg.norm(wanted),
              "step adapter disagrees with full prefix")
    print("PASS two-position source preflight",flush=True)


def prompt_graph(model,sample,capacity,n,*,window=False):
    from capture import capture
    _,example=prepare(model,sample,capacity,window=window)
    example["input_ids"]=sample["input_ids"].repeat(1,n)
    example["position"]=torch.arange(n,dtype=torch.int64)
    example["mask"]=torch.triu(torch.full((1,1,n,capacity),torch.finfo(torch.float32).min),1)
    module=Step(model,last_only=True)
    scores,*_=module(**example)
    wanted=model(input_ids=example["input_ids"],use_cache=False).logits[:,-1:,:]
    check(scores.shape==wanted.shape and torch.isfinite(scores).all().item() and
          torch.linalg.norm(scores-wanted)<=1e-4*torch.linalg.norm(wanted),"prefill source drift")
    return capture(module,example)


def prepare(model,sample,capacity,*,window=False):
    check(2<=capacity<=(512 if window else 64) and capacity<=model.config.max_position_embeddings,"context limit")
    check(set(sample)=={"input_ids"} and sample["input_ids"].shape==(1,1)
          and sample["input_ids"].dtype==torch.int64,"step requires one int64 token")
    window=getattr(model.config,"sliding_window",None)
    check(not window or capacity<=window,"sliding attention needs a different mask")
    probe=model(**sample,use_cache=True)
    cache=probe.cache if hasattr(probe,"cache") else probe.past_key_values
    check(isinstance(cache,DynamicCache),"requires a dense DynamicCache")
    states=([(layer.keys,layer.values) for layer in cache.layers] if hasattr(cache,"layers")
            else cache.to_legacy_cache())
    check(states and all(len(pair)==2 for pair in states),"expected key/value pairs")
    example=dict(sample,position=torch.zeros(1,dtype=torch.int64),
                 mask=torch.zeros(1,1,1,capacity))
    size=0
    for j,t in enumerate(x for pair in states for x in pair):
        check(t.ndim==4 and t.shape[0]==t.shape[2]==1 and t.dtype==torch.float32,"cache layout")
        size+=t.numel()*capacity*t.element_size()
        check(size*2<=6<<30,"state limit")
        example[f"state_{j}"]=t.new_zeros(1,t.shape[1],capacity,t.shape[-1])
    print("cache",len(states),"pairs",capacity,"positions",size,"bytes per stream",flush=True)
    module=Step(model)
    preflight(module,example)
    return module,example
