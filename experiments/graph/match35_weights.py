"""E368. Check every source language tensor and probe local Splash loaders."""
from collections import Counter
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import numpy as np
from safetensors import safe_open
import torch

from match35_convert import BASE,MODEL,SOURCE,digest
from hybrid_replay import check
sys.path.insert(0,str((BASE/"gguf-py").resolve()))
from gguf import GGUFReader


def splash():
    root = Path("/opt/homebrew/opt/splash/libexec")
    exe = root/"engine/splash"
    print("Splash",subprocess.check_output(["splash","--version"],text=True).strip(),digest(exe))
    print("families",list(json.loads(subprocess.check_output([exe,"families"]))))
    def probe(kind,*args):
        p = subprocess.run([exe,"model-check",kind,"none",*args],text=True,capture_output=True,timeout=30)
        message = (p.stdout+p.stderr).strip()
        print("model-check",kind,p.returncode,message[:500])
        check(p.returncode and "no supported model" in message,"review new Splash compatibility")
    probe("mlx-affine",SOURCE/"config.json")
    sys.path.insert(0,str(root))
    from install import gguf,models
    with tempfile.TemporaryDirectory(dir=BASE) as d,MODEL.open("rb") as f:
        header = gguf.Metadata(f,tensors=True)
        directory = Path(d)/"target"
        directory.mkdir()
        (directory/MODEL.name).write_bytes(header.raw)
        try:
            gguf.require_quantized([gguf.tensor_values(header)])
        except models.ModelError as e:
            print("GGUF admission",str(e)[:350])
        cfg = Path(d)/"config.json"
        cfg.write_bytes(models.json_bytes(gguf.model_config(header)))
        probe("gguf",cfg,directory)


def main():
    torch.set_num_threads(4)
    print("GGUF",digest(MODEL))
    cfg = json.loads((SOURCE/"config.json").read_text())["text_config"]
    check(cfg["linear_num_key_heads"]==cfg["linear_num_value_heads"],"requires V reorder")
    reader = GGUFReader(str(MODEL))
    tensors = {v.name:v for v in reader.tensors}
    count = Counter()
    seen = set()
    prefix = "model.language_model."
    with safe_open(next(SOURCE.glob("*.safetensors")),framework="pt") as f:
        def verify(target,*names,op="copy"):
            source = [prefix+s for s in names]
            check(not seen.intersection(source),"duplicate tensor")
            seen.update(source)
            a = [f.get_tensor(s) for s in source]
            x = torch.cat(a) if len(a)>1 else a[0]
            v = tensors.pop(target)
            check(list(v.shape[::-1])==list(x.squeeze().shape),"shape "+target)
            if v.tensor_type.name=="BF16":
                check(x.dtype==torch.bfloat16 and op=="copy","matrix conversion")
                expected = x.view(torch.uint8).numpy()
                count["BF16 bytes"] += expected.nbytes
                key = "merged" if len(a)>1 else "direct"
            else:
                check(v.tensor_type.name=="F32","precision")
                y = x.float().squeeze()
                if op=="norm":
                    y = y+1
                elif op=="decay":
                    y = -torch.exp(y)
                expected = y.numpy().view(np.uint8)
                key = "F32 "+op
            check(np.array_equal(expected.reshape(-1),v.data.view(np.uint8).reshape(-1)),"value "+target)
            count[key]+=1
        verify("token_embd.weight","embed_tokens.weight")
        verify("output_norm.weight","norm.weight",op="norm")
        for i,kind in enumerate(cfg["layer_types"]):
            def field(dst,*names,op="copy"):
                verify(f"blk.{i}."+dst,*(f"layers.{i}."+s for s in names),op=op)
            field("attn_norm.weight","input_layernorm.weight",op="norm")
            field("post_attention_norm.weight","post_attention_layernorm.weight",op="norm")
            for s in ("up","down","gate"):
                field("ffn_"+s+".weight","mlp."+s+"_proj.weight")
            if kind=="full_attention":
                for s in ("q","k","v","o"):
                    field("attn_"+("output" if s=="o" else s)+".weight","self_attn."+s+"_proj.weight")
                for s in ("q","k"):
                    field("attn_"+s+"_norm.weight","self_attn."+s+"_norm.weight",op="norm")
            else:
                check(kind=="linear_attention","layer kind")
                field("ssm_a","linear_attn.A_log",op="decay")
                field("ssm_conv1d.weight","linear_attn.conv1d.weight")
                field("ssm_dt.bias","linear_attn.dt_bias")
                field("ssm_beta_alpha.weight","linear_attn.in_proj_b.weight","linear_attn.in_proj_a.weight")
                field("attn_qkv_gate.weight","linear_attn.in_proj_qkv.weight","linear_attn.in_proj_z.weight")
                field("ssm_norm.weight","linear_attn.norm.weight")
                field("ssm_out.weight","linear_attn.out_proj.weight")
        check(seen=={k for k in f.keys() if k.startswith(prefix)} and not tensors,"tensor coverage")
    print("verified",len(seen),"source tensors",len(reader.tensors),"GGUF tensors",dict(count))
    splash()
    print("PASS exact text conversion and local compatibility checks")


if __name__=="__main__":
    main()
