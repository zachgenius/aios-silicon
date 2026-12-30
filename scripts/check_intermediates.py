"""E613. Instrument a *trusted* single-row Pythia-70M ARM64 program.
This is a test harness, never a runtime dependency. Reject changes in the
schedule instead of silently associating a different call with a layer.
"""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
import numpy as np

from check_source_capture import metadata, require, response

ROOT = Path(__file__).resolve().parents[1]
# fn numbers refer to the reviewed E607 one-row guest only.
PROGRAM = '2de7cd10e78d285390f6fd0687cec26f97cdda034a34884f401c48fbe640d0c2'


def traced(pkg, ids):
    code = (pkg/'program.inc').read_text()
    require(hashlib.sha256(code.encode()).hexdigest() == PROGRAM, "different guest")
    columns = []
    counts = {}
    def record(match):
        fn, addr = map(int, match.groups())
        i = counts.get(fn, 0)
        counts[fn] = i+1
        name, width = {0: ('embedding', 512), 7: ('norm', 512), 8: ('qkv',1536),
                       21: ('kv',512), 28: ('attention',512), 31: ('mlp',512),
                       32: ('residual',512), 33: ('logits',50304)}[fn]
        columns.append((name+str(i), width))
        if fn == 21:
            # Read the actual new cache row, once for every head.
            return match[0]+f' for(uint h=0;h<8;h++) dump(m+{addr}+(h*32+step)*256,64);'
        return match[0]+f' dump(m+{addr},{width});'
    code = re.sub(r'^    fn(0|7|8|21|28|31|32|33)\(.*?,m\+(\d+),err\);',record,code,flags=re.M)
    require(counts == {0:1,7:13,8:6,21:12,28:6,31:6,32:12,33:1}, "schedule")
    src = """
#define AIOS_KERNEL_TEST
#include "guest.cpp"
#include "layout.h"
#include <stdio.h>
static uint step;
static void dump(unsigned char* ptr, uint count){ fwrite(ptr,4,count,stdout); }
""" + code + """
alignas(64) static unsigned char m[dataBytes];
int main(){
    if(fread(m,1,weightBytes,stdin)!=weightBytes)return 1;
    uint token, error=0;
    for(step=0; fread(&token,4,1,stdin)==1; step++){
        if(step>=contextLimit)return 2;
        *reinterpret_cast<long*>(m+inputs[0].off)=token;
        *reinterpret_cast<long*>(m+inputs[1].off)=step;
        auto mask=reinterpret_cast<float*>(m+inputs[2].off);
        for(uint i=0;i<contextLimit;i++)mask[i]=i<=step?0.f:-__FLT_MAX__;
        evaluate(m,&error);
        if(error)return 3;
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/'tap'
        subprocess.run(['xcrun','clang++','-std=c++20','-O3','-ffp-contract=off',
            '-fno-strict-aliasing','-fno-builtin','-iquote',ROOT/'experiments/freestanding',
            '-iquote',pkg,'-x','c++','-','-o',exe],input=src.encode(),check=True)
        raw = subprocess.check_output([exe],input=(pkg/'data.bin').read_bytes()+
                                      np.asarray(ids,dtype='<u4').tobytes())
    rows = np.frombuffer(raw,dtype='<f4').reshape(len(ids),sum(n for _,n in columns))
    require(np.isfinite(rows).all(), "nonfinite intermediate")
    cuts = np.cumsum([n for _,n in columns])[:-1]
    return dict(zip([k for k,_ in columns],np.split(rows,cuts,axis=1),strict=True))


def compare(source, pkg, fixture):
    import torch
    from transformers import AutoModelForCausalLM
    import sys
    sys.path.insert(0,str(ROOT/'experiments/freestanding'))
    from survey import sources
    with np.load(fixture, allow_pickle=False) as z:
        require(sources(source)==metadata(pkg)['source']==json.loads(z['source'].item()),'source mismatch')
        ids, lengths, original = z['ids'].tolist(), z['lengths'].tolist(), z['logits']
    require(len(ids)==32 and lengths==[16,31,32], 'E609 fixture')
    native = traced(pkg, ids)
    for n in lengths:
        require(np.array_equal(native['logits0'][n-1], response(pkg,ids[:n],50304)), 'probe changed scores')
    torch.set_num_threads(3)
    model = AutoModelForCausalLM.from_pretrained(str(source),local_files_only=True,
        trust_remote_code=False,dtype=torch.float32,attn_implementation='eager',use_safetensors=True).eval()
    layers = model.gpt_neox.layers
    def oracle(incremental):
        parts = {}
        handles = []
        def watch(module, name):
            def tap(_, args, y):
                if isinstance(y, tuple):
                    y = y[0]
                parts.setdefault(name,[]).append(y[0].detach().clone().numpy())
            handles.append(module.register_forward_hook(tap))
        watch(model.gpt_neox.embed_in,'embedding0')
        for i,layer in enumerate(layers):
            watch(layer.input_layernorm,'norm'+str(i*2))
            watch(layer.attention.query_key_value,'qkv'+str(i))
            watch(layer.attention.dense,'attention'+str(i))
            watch(layer.post_attention_layernorm,'norm'+str(2*i+1))
            watch(layer.mlp,'mlp'+str(i))
            watch(layer,'residual'+str(2*i+1))
        watch(model.gpt_neox.final_layer_norm,'norm12')
        watch(model.get_output_embeddings(),'logits0')
        cache = None
        with torch.no_grad():
            for block in ([[t] for t in ids] if incremental else [ids]):
                cache = model(torch.tensor([block]),cache=cache,use_cache=True).cache
        for h in handles:
            h.remove()
        result = {k:np.concatenate(v) for k,v in parts.items()}
        for i,layer in enumerate(cache.layers):
            for j,v in enumerate((layer.keys,layer.values)):
                result['kv'+str(i*2+j)] = v[0].transpose(0,1).reshape(len(ids),512).numpy()
        return result
    full, cached = oracle(False), oracle(True)
    def error(a,b):
        d = np.asarray(a,dtype=np.float64)-b
        require(np.isfinite(d).all(), 'nonfinite comparison')
        return [float(np.abs(d).max()),float(np.mean(d*d)**.5)]
    require(np.array_equal(full['logits0'][np.array(lengths)-1],original),'different full oracle')
    for k,rows in native.items():
        if k not in full:
            continue
        print(json.dumps(dict(stage=k, native_vs_full=error(rows,full[k]),
                              native_vs_cached=error(rows,cached[k]),cached_vs_full=error(cached[k],full[k]))))
    # Replay the two-pass mean and variance in the emitted precision and order.
    for i,layer in enumerate(layers):
        x = native['embedding0' if i==0 else 'residual'+str(i*2-1)]
        norm = layer.input_layernorm
        mu = x.astype('d').mean(-1,keepdims=True).astype('f')
        var = ((x.astype('d')-mu)**2).mean(-1,keepdims=True).astype('f')
        tmp = (x-mu)*(np.float32(1)/np.sqrt(var+np.float32(norm.eps)))
        y = tmp*norm.weight.detach().numpy()+norm.bias.detach().numpy()
        require(np.array_equal(y,native['norm'+str(i*2)]),'norm schedule mismatch')
        # K/V in each layer: unrotated channels and values are direct copies.
        qkv = native['qkv'+str(i)].reshape(32,8,3,64)
        for j,start in enumerate((16,0)):
            store = native['kv'+str(i*2+j)].reshape(32,8,64)
            require(np.array_equal(store[:,:,start:],qkv[:,:,j+1,start:]),'cache write')
    # Recreate the 16 ARM FMA lanes, then the pairwise reduction. The product
    # of FP16 and FP32 fits in FP64. Round back to FP32 after each addition.
    linear = layers[0].attention.query_key_value
    w = linear.weight.detach().numpy().astype('d')
    x = native['norm0'].astype('d')
    sums = np.zeros((len(ids),len(w),16),dtype='f')
    for i in range(0,w.shape[1],16):
        sums += x[:,None,i:i+16]*w[None,:,i:i+16]
    sums = sums.reshape(len(ids),len(w),4,4)
    pair = (sums[:,:,0]+sums[:,:,1])+(sums[:,:,2]+sums[:,:,3])
    dot = (pair[:,:,0]+pair[:,:,1])+(pair[:,:,2]+pair[:,:,3])
    require(np.array_equal(dot+linear.bias.detach().numpy(),native['qkv0']), 'ARM lane reduction')
    # Isolate a single source of perturbation in the unchanged FP32 forward.
    with torch.no_grad():
        for label,mod,key in [('norm0',layers[0].input_layernorm,'norm0'),
                              ('qkv0',linear,'qkv0'),('layer3',layers[3],'residual7')]:
            replacement = torch.from_numpy(native[key].copy()).unsqueeze(0)
            h = mod.register_forward_hook(lambda *_: replacement)
            try:
                y = model(torch.tensor([ids]),use_cache=False).logits[0].numpy()
            finally:
                h.remove()
            print(json.dumps(dict(replaced=label, rows={n:error(y[n-1],full['logits0'][n-1])
                                                       for n in lengths})))
    print('PASS: guest rows, matched norms, first projection and KV writes')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('source','pkg','fixture'):
        parser.add_argument(name,type=Path)
    compare(**vars(parser.parse_args()))
