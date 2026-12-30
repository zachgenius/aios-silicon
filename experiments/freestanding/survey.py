"""Inspect the captured operation contracts without rendering source code."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from build import digest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"graph"))
from compiler import import_graph
from optimize import fuse
from state import transition


def capture(path,capacity):
    seed=np.ones((1,1),dtype=np.int64)
    graph,model=import_graph(path,dict(input_ids=seed),"causal-lm",capacity,window=True)
    return fuse(graph),model


def sources(path):
    files=[path/"config.json",path/"tokenizer.json",*sorted(path.glob("*.safetensors"))]
    return {p.name:digest(p) for p in files}


if __name__=="__main__":
    for name in sys.argv[1:]:
        path=Path(name)
        print("source",name,sources(path))
        g,model=capture(path,512)
        pairs=transition(g,512,window=True)
        print("state",len(pairs),"kernels",Counter(op for op,*_ in g.calls))
        from storage import preserve
        from typed_ops import operation
        packed=preserve(g,path)
        print("encoded constants",Counter(fmt for fmt,_ in packed.values()))
        failures=Counter()
        seen=set()
        for op,args,out,_ in g.calls:
            attrs=g.attrs.get(out.slot,{})
            formats=tuple(packed[x.slot][0] if x.slot in packed else x.dtype for x in args)
            try:
                operation(op,args,out,attrs,formats)
            except (ValueError,KeyError) as e:
                failures[op,str(e)]+=1
            key=(op,tuple(x.shape for x in args),out.shape,formats,str(attrs))
            if key not in seen:
                print(op,formats,[x.shape for x in args],out.shape,attrs)
                seen.add(key)
        print("unsupported calls",sum(failures.values()),failures)
        del model,g,packed
