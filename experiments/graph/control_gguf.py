"""Repackage the pinned BF16 fixture for the external llama.cpp control only."""
import hashlib
import json
from pathlib import Path
import gguf
import numpy as np
from safetensors import safe_open

root=Path("models/qwen3")
out=Path("build/capture/perf/compare.gguf")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    for row in Path("experiments/qwen/SHA256SUMS").read_text().splitlines():
        sha,name=row.split()
        if digest(root/name)!=sha:
            raise ValueError(name)
        print(name,sha)
    config=json.loads((root/"config.json").read_text())
    tok=json.loads((root/"tokenizer.json").read_text())
    w=gguf.GGUFWriter(out,"qwen3")
    w.add_name("Qwen3-0.6B")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    w.add_context_length(config["max_position_embeddings"])
    w.add_embedding_length(config["hidden_size"])
    w.add_block_count(config["num_hidden_layers"])
    w.add_feed_forward_length(config["intermediate_size"])
    w.add_head_count(config["num_attention_heads"])
    w.add_head_count_kv(config["num_key_value_heads"])
    w.add_key_length(config["head_dim"])
    w.add_value_length(config["head_dim"])
    w.add_rope_freq_base(config["rope_theta"])
    w.add_layer_norm_rms_eps(config["rms_norm_eps"])
    vocab=config["vocab_size"]
    tokens=[f"[PAD{i}]" for i in range(vocab)]
    types=[gguf.TokenType.UNUSED]*vocab
    for text,i in tok["model"]["vocab"].items():
        tokens[i],types[i]=text,gguf.TokenType.NORMAL
    for t in tok["added_tokens"]:
        tokens[t["id"]]=t["content"]
        types[t["id"]]=gguf.TokenType.CONTROL if t["special"] else gguf.TokenType.USER_DEFINED
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges([" ".join(m) if isinstance(m,list) else m for m in tok["model"]["merges"]])
    w.add_bos_token_id(config["bos_token_id"])
    w.add_eos_token_id(config["eos_token_id"])
    w.add_add_bos_token(False)
    names=gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3,config["num_hidden_layers"])
    with safe_open(root/"model.safetensors",framework="pt") as src:
        import torch
        if not torch.equal(src.get_tensor("lm_head.weight"),src.get_tensor("model.embed_tokens.weight")):
            raise ValueError("untied head")
        shapes={}
        for name in src.keys():
            if name=="lm_head.weight":
                continue
            target=names.get_name(name,try_suffixes=(".weight",))
            t=src.get_tensor(name)
            if not target or t.dtype!=torch.bfloat16 or target in shapes:
                raise ValueError(name)
            if t.ndim==1:
                data=t.float().numpy()
                w.add_tensor(target,data)
            else:
                data=t.view(torch.uint16).numpy()
                w.add_tensor(target,data,raw_dtype=gguf.GGMLQuantizationType.BF16)
            shapes[target]=hashlib.sha256(data).digest()
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
    actual={t.name:hashlib.sha256(t.data).digest() for t in gguf.GGUFReader(str(out)).tensors}
    if actual!=shapes or len(actual)!=310:
        raise ValueError("payload mismatch")
    print("external control verified",len(actual),"tensors, BF16 matrices, FP32 norms",digest(out))


if __name__=="__main__":
    main()
