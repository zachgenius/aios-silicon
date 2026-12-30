"""E333–335. Capture a complete upstream causal LM, then test a separate dynamic cache."""
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import torch
from transformers import DynamicCache, StaticCache
from cache_links import discover, links_for, tensors
from ir import check
from resident_build import link
from route_native import ROOT, deploy
from unroll import unroll


class Forward(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model = model

    def forward(self,hidden,cache,**kw):
        out = self.model(input_ids=hidden,cache=cache,use_cache=True,output_hidden_states=True)
        return out.logits,*out.hidden_states


def seeded():
    from transformers import OlmoHybridConfig, OlmoHybridForCausalLM
    torch.manual_seed(333)
    cfg = OlmoHybridConfig(vocab_size=256,pad_token_id=0,eos_token_id=1,hidden_size=64,
        intermediate_size=112,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
        layer_types=["linear_attention","linear_attention","full_attention"],
        linear_num_key_heads=2,linear_num_value_heads=4,linear_key_head_dim=16,linear_value_head_dim=24)
    cfg._attn_implementation = "eager"
    return OlmoHybridForCausalLM(cfg).eval()


def challenge(g,paths,links):
    targets = {k:None for k in g.outputs}
    targets.update({k:n for n,k in links.items()})
    rejected = 0
    for a,b in combinations(links,2):
        x,y = g.inputs[a],g.inputs[b]
        if (x.dtype,x.shape)!=(y.dtype,y.shape):
            continue
        swapped = {**targets,links[a]:b,links[b]:a}
        try:
            links_for(g,paths,swapped,ordered=True)
        except ValueError:
            rejected += 1
        else:
            raise ValueError(f"swapped states accepted {a} {b}")
    check(rejected,"missing same-layout challenge")
    print("rejected all",rejected,"pairwise same-layout swaps")


@contextmanager
def worker(exe,mode):
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen([exe.resolve(),mode],cwd="/",stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE,stderr=log)
        try:
            yield p
            p.stdin.close()
            check(p.wait(timeout=120)==0 and not p.stdout.read(1),"worker exit")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            log.seek(0)
            print(log.read().decode()[-500:].strip())
            p.stdin.close()
            p.stdout.close()


def read(p,v):
    raw = p.stdout.read(v["bytes"])
    check(len(raw)==v["bytes"],"incomplete tensor "+v["name"])
    return np.frombuffer(raw,dtype=v["dtype"]).reshape(v["shape"])


def compare(actual,expected,name,peaks):
    check(actual.dtype==expected.dtype and actual.shape==expected.shape,"layout "+name)
    if expected.dtype==np.int64:
        check(np.array_equal(actual,expected),"counter "+name)
        return
    # Accumulate in FP64 without threading a BLAS call per state.
    diff = actual.astype(float)-expected
    e = float(np.sqrt(np.sum(diff*diff)/max(np.sum(np.square(expected,dtype=float)),1e-24)))
    check(np.isfinite(e),"nonfinite "+name)
    peaks[name] = max(e,peaks.get(name,0.))


def validate(root,spec,model,paths,prompts,order):
    inverse = {key:paths[n] for n,key in spec["links"].items()}
    cache,peaks,saved,results = {},{}, {}, []
    positions = [0,0]
    wire = bytearray()
    predictions = [[],[]]
    with worker(root/"resident","observe") as p:
        for stream,reset in order:
            if reset:
                cache[stream] = DynamicCache(config=model.config)
                positions[stream] = 0
                predictions[stream].clear()
            t = positions[stream]
            prompt = prompts[stream]
            token = prompt[t] if t<len(prompt) else predictions[stream][-1]
            packet = struct.pack("<IIq",stream,reset,token)
            wire.extend(packet)
            p.stdin.write(packet)
            p.stdin.flush()
            refs = model(input_ids=torch.tensor([[token]]),cache=cache[stream],
                         use_cache=True,output_hidden_states=True)
            public = iter((refs.logits,*refs.hidden_states))
            fields = tensors(cache[stream])
            payload = bytearray()
            idx = 0
            for v in spec["outputs"]:
                a = read(p,v)
                key = v["name"].split("/")[1]
                if key in inverse:
                    path = inverse[key]
                    if path in fields:
                        b = fields[path].numpy()
                        if a.shape!=b.shape:
                            check(a.ndim==4 and a.shape[-2]==64 and b.shape[-2]==t+1,"prefix")
                            check(not np.any(a[:,:,t+1:]),"nonzero unused suffix")
                            a = a[:,:,:t+1]
                    else:
                        check(a.dtype==np.int64 and a.shape==(),"missing dynamic field")
                        b = np.array(cache[stream].layers[path[0]].get_seq_length(),dtype=np.int64)
                    name = str(path[1])
                else:
                    b = next(public).numpy()
                    name = "hidden" if idx else "logits"
                    if not idx:
                        pred = int(a.argmax())
                        check(pred==int(b.argmax()),f"greedy disagreement stream {stream} at {t}")
                        predictions[stream].append(pred)
                    payload.extend(a.tobytes())
                    idx += 1
                compare(a,b,name,peaks)
            check(next(public,None) is None,"incomplete outputs")
            check(saved.setdefault((stream,t),payload)==payload,"reset mismatch")
            results.append(bytes(payload))
            positions[stream] += 1
            if len(results)%5==0:
                print("position checks",len(results),"peak",max(peaks.values()))
    print("verified positions",len(order),"max relative L2",peaks,"predictions",predictions)
    check(max(peaks.values())<1e-4,"relative error limit")
    p = subprocess.run([(root/"resident").resolve(),"run"],cwd="/",input=wire,
                       capture_output=True,timeout=150)
    print(p.stderr.decode().strip())
    check(p.returncode==0 and p.stdout==b"".join(results) and
          f"commands={len(order)} waits={len(order)} state_readback=0" in p.stderr.decode(),
          "private replay")
    return predictions


@torch.no_grad()
def compile_lm(model,source,prompts,order,name,*,replay=False):
    cfg = model.config
    print(type(model).__name__,"layers",cfg.num_hidden_layers,"vocabulary",cfg.vocab_size)
    g,paths,links,_ = discover(Forward(model),cfg,torch.tensor([[7]]),other=torch.tensor([[8]]),
        cache=StaticCache(config=cfg,max_cache_len=64),ordered=True,visible=cfg.num_hidden_layers+2)
    challenge(g,paths,links)
    program = unroll(g,1,links)
    root = Path(tempfile.mkdtemp(dir=ROOT,prefix="hybrid-"+name+"-"))/"image"
    if replay:
        from emit import build
        build(program,root,source,archive=True,resident_replay=True)
    else:
        deploy(program,root,source,archive=True)
    spec = link(root,program,links,1)
    if replay:
        from hybrid_schedule import emit_schedule
        emit_schedule(root,program,links)
    print("image",root)
    predictions = validate(root,spec,model,paths,prompts,order)
    (ROOT/("hybrid-"+name)).write_text(str(root.resolve())+"\n")
    print("PASS full hidden states, logits, greedy IDs, all cache tensors, resets and private replay")
    return predictions


if __name__=="__main__":
    torch.set_num_threads(4)
    order = [(0,1),(1,1),(0,0),(1,0),(0,1),(1,0),(0,0),(1,1)]+[(0,0)]*55+[(1,0)]
    compile_lm(seeded(),None,[[5,7,11,2],[3,8,9]],order,"seeded")
