"""Identify fixed cache tensors by observed mutation and exported input identity."""
from copy import deepcopy
import torch
from capture import lower_export
from ir import check


def tensors(cache):
    """Tensor fields and keyed state slots on the upstream cache layers."""
    found = {}
    for i,layer in enumerate(cache.layers):
        for field,value in vars(layer).items():
            entries = value.items() if isinstance(value,dict) else [(None,value)]
            for key,t in entries:
                if torch.is_tensor(t):
                    check(t.device.type=="cpu" and t.layout==torch.strided and t.numel(),"cache storage")
                    found[i,field,key] = t
    check(found and len({x.untyped_storage().data_ptr() for x in found.values()})==len(found),
          "aliased or empty cache")
    return found


class Expose(torch.nn.Module):
    """Lift discovered locations to flat tensor arguments before functionalization."""
    def __init__(self,layer,cache,paths):
        super().__init__()
        self.layer = layer
        self.cache = cache
        self.paths = paths

    def forward(self,hidden,**slots):
        for name,(i,field,key) in self.paths.items():
            layer = self.cache.layers[i]
            if key is None:
                setattr(layer,field,slots[name])
            else:
                getattr(layer,field)[key] = slots[name]
        extra = {k:v for k,v in slots.items() if k not in self.paths}
        return self.layer(hidden,cache=self.cache,position_embeddings=None,**extra)


def observe(layer,hidden,cache,**extra):
    before = tensors(cache)
    versions = {path:v._version for path,v in before.items()}
    layouts = {path:(v.shape,v.dtype,v.stride(),v.data_ptr()) for path,v in before.items()}
    layer(hidden,cache=cache,position_embeddings=None,**extra)
    after = tensors(cache)
    check(before.keys()==after.keys(),"cache topology changed")
    changed = []
    for path,x in after.items():
        check(x is before[path] and layouts[path]==(x.shape,x.dtype,x.stride(),x.data_ptr()),
              "replaced or resized cache tensor")
        if x._version!=versions[path]:
            changed.append(path)
    check(changed,"no observed writes")
    return changed


def links_for(g,paths,targets,*,ordered=False,extra=()):
    # A compatible extent never identifies the receiving state by itself.
    check(set(g.inputs)==set(paths)|{"hidden"}|set(extra) and len(set(paths.values()))==len(paths),"state identities")
    check(set(targets)==set(g.outputs),"output coverage")
    origins = {v.slot:{key} for key,v in g.inputs.items()}
    origins.update({slot:set() for slot in g.constants})
    for _,args,y,_ in g.calls:
        origins[y.slot] = set().union(*(origins[x.slot] for x in args))
    links = {}
    for key,name in targets.items():
        if name is None:
            continue
        check(name in paths and name not in links,"duplicate or unknown mutation")
        old,new = g.inputs[name],g.outputs[key]
        check((old.shape,old.dtype)==(new.shape,new.dtype) and old.slot!=new.slot,"state layout")
        check(name in origins[new.slot],"state lineage")
        compatible = {k for k in paths if k in origins[new.slot] and
                      (g.inputs[k].shape,g.inputs[k].dtype)==(new.shape,new.dtype)}
        if ordered:
            # A later layer reads earlier state through its input activations.
            # Writers must still depend on their own slot and cannot read a
            # future layer. Never use output order or shape to infer the link.
            owner = paths[name][0]
            check(all(paths[k][0]<=owner for k in paths if k in origins[new.slot]),
                  "future cache dependency")
            compatible = {k for k in compatible if paths[k][0]==owner}
        check(compatible=={name},"ambiguous same-layout state")
        links[name] = key
    check(set(links)==set(paths) and len({g.outputs[k].slot for k in links.values()})==len(paths),
          "missing or aliased state outputs")
    return links


@torch.no_grad()
def discover(layer,config,hidden,*,cache=None,other=None,ordered=False,visible=1,extra=None):
    from transformers import DynamicCache
    extra = {} if extra is None else extra
    check(not set(extra)&{"hidden","cache","position_embeddings"},"reserved input")
    if cache is None:
        cache = DynamicCache(config=config)
    layer(hidden,cache=cache,position_embeddings=None,**extra)
    paths = observe(layer,hidden,cache,**extra)
    check(paths==observe(layer,hidden*.7 if other is None else other,cache,**extra),"unstable cache writers")
    locations = {f"slot{i}":path for i,path in enumerate(paths)}
    check(not set(extra)&set(locations),"state name conflict")
    leaves = tensors(cache)
    values = {name:torch.zeros_like(leaves[path]) for name,path in locations.items()}
    # Capture a warm single-step branch with explicit zero initial state.
    module = Expose(layer,deepcopy(cache),locations)
    ep = torch.export.export(module,(hidden,),kwargs={**extra,**values},strict=False).run_decompositions({})
    targets = {str(i):s.target if s.kind.name=="USER_INPUT_MUTATION" else None
               for i,s in enumerate(ep.graph_signature.output_specs)}
    inputs = dict(hidden=hidden,**extra,**values)
    graph = lower_export(ep,inputs,mutations=locations)
    links = links_for(graph,locations,targets,ordered=ordered,extra=extra)
    check(len(graph.outputs)==len(links)+visible,"visible output count")
    for name,path in locations.items():
        v = graph.inputs[name]
        print("state",name,path,"output",links[name],v.dtype,v.shape,v.size)
    return graph,locations,links,cache
