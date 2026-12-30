"""Check the E31 or E32 image against both hashed E29 controls and the frozen specification."""
from contextlib import ExitStack
import hashlib
import json
import math
import mmap
import sys
from pathlib import Path

from allocate import validate
from compile import HASHES, require, schema, unique
from test_mixed import DIGESTS

GROUP = {"q_proj":2,"k_proj":2,"v_proj":2,"o_proj":4,"gate_proj":8,"up_proj":8,"down_proj":16}
FIELDS = {"input_layernorm":"input","q_proj":"qkv","q_norm":"qnorm","k_norm":"knorm",
          "o_proj":"out","post_attention_layernorm":"post","gate_proj":"gate_up","down_proj":"down"}


def check(sensitivity=False):
    variant = "sensitivity" if sensitivity else "layers"
    policy = json.loads(Path(__file__).with_name(variant+".json").read_text())
    validate(policy)
    bad = [policy[:-1],policy+[0], [6]*27+[1], [6]*27+[32], [6]*27+[True],
           [6]*27+[6.0], [0]*28, [30]*28, [6]*27+[4], [6]*27+[8+4]]
    for item in bad:
        try:
            validate(item)
        except ValueError:
            continue
        raise AssertionError("invalid layer allocation accepted")
    with ExitStack() as stack:
        def load(folder,filename):
            root = Path("build")/folder
            meta = json.loads((root/"manifest.json").read_text(),object_pairs_hook=unique)
            stream = stack.enter_context((root/filename).open("rb"))
            data = stack.enter_context(mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ))
            require(hashlib.sha256(data).hexdigest()==meta["sha256"] and
                    meta["source"]==HASHES["model.safetensors"],"wrong digest")
            return meta,data

        m,image = load("qwen-"+variant,"weights."+variant)
        require(m["format"]=="aios-layers-v1" and m["bits"]=="mixed" and m["masks"]==policy and
                m["alias"]=={"lm_head.weight":"model.embed_tokens.weight"} and
                m["group"]==32 and m["scale"]=="F32LE","wrong format or masks")
        controls = {}
        for b,digest in DIGESTS.items():
            info,data = load(f"qwen-q{b}",f"weights.q{b}")
            require(info["sha256"]==digest,"control drift")
            controls[b] = info["tensors"],data
        shapes = schema()
        order = list(controls[4][0])
        require(order==list(m["tensors"])==list(controls[8][0]) and
                set(order)==set(shapes)-{"lm_head.weight"},"tensor order")
        offsets = [{} for _ in policy]
        pos = 0
        counts = {4:0,8:0,16:0}
        for key in order:
            shape = shapes[key]
            name = key.split(".")[-2]
            bits = 16 if len(shape)==1 else 4
            if key.startswith("model.layers."):
                l = int(key.split(".")[2])
                if name in FIELDS:
                    offsets[l][FIELDS[name]] = pos
                if len(shape)==2 and policy[l]&GROUP[name]:
                    bits = 8
            n = math.prod(shape)
            length = 2*n if bits==16 else n//32*(4+4*bits)
            require(pos%256==0 and m["tensors"][key]==dict(offset=pos,bytes=length,bits=bits,shape=shape),key)
            for b in ((4,8) if bits==16 else (bits,)):
                items,raw = controls[b]
                start = items[key]["offset"]
                require(items[key]["bytes"]==length and items[key]["bits"]==bits,key)
                for j in range(0,length,1<<20):
                    end = min(j+(1<<20),length)
                    require(image[pos+j:pos+end]==raw[start+j:start+end],key)
            pos += length
            counts[bits] += 1
        require(offsets==m["bindings"] and m["layout"]==dict(layers=offsets[0]["input"],
                finalNorm=pos-2048,bytes=pos) and pos==len(image)==460701696,"block offsets or size")
        high = sum(sum(bool(mask&b)*n for b,n in ((2,3),(4,1),(8,2),(16,1))) for mask in policy)
        require(counts=={4:197-high,8:high,16:113},"unexpected tensor counts")
        label = "E32" if sensitivity else "E31"
        print(f"{label} layout q4={197-high} q8={high} norms=113 bindings=28 negative={len(bad)} "
              f"checked_bytes={pos} sha256={m['sha256']}")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--sensitivity"]),"unknown image")
    check(bool(sys.argv[1:]))
