"""Capture two bounded programs. Larger KV storage is linked only after a graph proof."""
from pathlib import Path
import sys
import numpy as np
import torch

from compiler import import_graph
from emit import build
from step import prompt_graph
from ir import check


@torch.no_grad()
def create(path,root,tile=64):
    check(tile in (64,128,256),"unsupported tile")
    wide=tile>64
    seed=np.array([[1]],dtype=np.int64)
    graph,model=import_graph(path,{"input_ids":seed},"auto",tile,window=wide)
    cfg=model.config
    check(32768<=cfg.max_position_embeddings and not getattr(cfg,"sliding_window",None),
          "requires at least 32768 dense positions")
    check(not getattr(cfg,"rope_scaling",None),"dynamic positions not supported")
    pre=prompt_graph(model,dict(input_ids=torch.from_numpy(seed)),tile,tile,window=wide)
    build(graph,root,path,context=tile,opt="indexed",prompt=pre,window=wide)
    from window_plan import emit
    emit(root,graph,pre,cfg.max_position_embeddings)
    print("bounded image",root,"source limit",cfg.max_position_embeddings)
    return pre


if __name__=="__main__":
    create(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 64)
