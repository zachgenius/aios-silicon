"""External reference only. MLX-LM model, fresh cache, exactly k greedy forwards."""
from importlib.metadata import version
from pathlib import Path
import struct
import sys
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model


def main():
    model,_=load_model(Path(sys.argv[1]))
    mx.eval(model.parameters())
    print("mlx-lm",version("mlx-lm"),"mlx",version("mlx"),mx.default_device(),
          model.language_model.model.embed_tokens.weight.dtype,file=sys.stderr)
    stream=sys.stdin.buffer
    for job in range(65):
        buf=stream.read(16)
        if not buf:
            return
        interval,n,k,eos=struct.unpack("<4I",buf)
        if job>=64 or interval!=64 or not n or not k or n+k-1>64 or eos!=0xffffffff:
            raise ValueError("bounds")
        ids=struct.unpack(f"<{n}I",stream.read(n*4))
        if max(ids)>=248320:
            raise ValueError("vocabulary")
        start=perf_counter_ns()
        cache=make_prompt_cache(model)
        x=mx.array([ids],dtype=mx.uint32)
        out=[]
        for i in range(k):
            x=mx.argmax(model(x,cache=cache)[:,-1,:],axis=-1,keepdims=True)
            mx.async_eval(x)
            out.append(x)
        tokens=[int(t.item()) for t in out]
        mx.synchronize()
        elapsed=(perf_counter_ns()-start)/1e6
        print(elapsed,elapsed,0,0,*tokens,flush=True)


if __name__=="__main__":
    main()
