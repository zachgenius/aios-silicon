"""Compare uncached, incremental and higher precision controls for selected prefixes."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

from check_source_capture import response, metadata, require


def compare(source, pkg, path):
    import torch
    from transformers import AutoModelForCausalLM
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"/"freestanding"))
    from survey import sources
    info = metadata(pkg)
    with np.load(path,allow_pickle=False) as data:
        require(info["source"] == sources(source) == json.loads(data["source"].item()), "source mismatch")
        ids, lengths, original = data["ids"].tolist(), data["lengths"].tolist(), data["logits"]
    require(0<len(ids)<=info["capacity"] and all(1<=n<=len(ids) for n in lengths), "bounds")
    torch.set_num_threads(3)
    model = AutoModelForCausalLM.from_pretrained(str(source),local_files_only=True,
        trust_remote_code=False,dtype=torch.float32,attn_implementation="eager",use_safetensors=True).eval()
    tokens = torch.tensor([ids])
    with torch.no_grad():
        prefix = [model(tokens[:,:n], use_cache=False).logits[0,-1].numpy() for n in lengths]
        cached = {}
        cache = None
        for n in range(1,len(ids)+1):
            result = model(tokens[:,n-1:n],cache=cache,use_cache=True)
            cache = result.cache
            require(cache is not None,"incremental reference needs a cache")
            if n in lengths:
                cached[n] = result.logits[0,-1].numpy()
        # Explicit internal casts in model code can still use float32.
        wider = model.double()(tokens,use_cache=False).logits[0].numpy()
    for n, full, single in zip(lengths, original, prefix, strict=True):
        scores = response(pkg,ids[:n],info["vocab"])
        def delta(a,b):
            diff = np.asarray(a,dtype=np.float64)-b
            require(np.isfinite(diff).all(), "invalid comparison")
            return dict(peak=float(np.abs(diff).max()),rms=float(np.sqrt(np.mean(diff**2))),
                        mean=float(diff.mean()),centered_rms=float(diff.std()))
        print(json.dumps(dict(length=n, tops=[int(row.argmax()) for row in
                    (scores,full,single,cached[n],wider[n-1])], guest_full=delta(scores,full),
                    prefix_full=delta(single,full), cached_full=delta(cached[n],full),
                    guest_cached=delta(scores,cached[n]), wider_full=delta(wider[n-1],full),
                    guest_wider=delta(scores,wider[n-1]))),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for arg in ("source","pkg","path"):
        cli.add_argument(arg,type=Path)
    args = cli.parse_args()
    compare(args.source,args.pkg,args.path)
