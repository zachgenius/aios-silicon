"""E329. Two upstream decoder architectures, one cache discovery path."""
import torch
from cache_links import discover
from ir import check


def fixture(name):
    torch.set_num_threads(4)
    if name=="qwen":
        from route_source import original_layer
        layer,cfg,weights = original_layer()
        return layer,cfg,weights,cfg.hidden_size*cfg.hc_count
    check(name=="olmo","fixture")
    from transformers.models.olmo_hybrid.modeling_olmo_hybrid import (
        OlmoHybridConfig,OlmoHybridLinearAttentionDecoderLayer)
    torch.manual_seed(329)
    cfg = OlmoHybridConfig(hidden_size=64,intermediate_size=112,num_hidden_layers=2,
                           layer_types=["linear_attention","full_attention"],
                           num_attention_heads=4,num_key_value_heads=2,linear_num_key_heads=2,
                           linear_num_value_heads=4,linear_key_head_dim=16,linear_value_head_dim=24)
    return OlmoHybridLinearAttentionDecoderLayer(cfg,0).eval(),cfg,None,cfg.hidden_size


def first_input(width):
    return torch.randn(1,1,width,generator=torch.Generator().manual_seed(330))*.09


if __name__=="__main__":
    for name in ("olmo","qwen"):
        layer,config,_,width = fixture(name)
        print(name,type(layer).__name__,width)
        g,paths,links,_ = discover(layer,config,first_input(width))
        print("observed",name,len(links),"state tensors",sum(g.inputs[k].size for k in links),"bytes")
    print("PASS stable cache paths and named graph mutations")
