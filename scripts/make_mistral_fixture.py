"""Optional, offline reference fixture. Never imported by the compiler."""
import argparse
import inspect
from pathlib import Path
import shutil


def create(dest, window, mixed=False):
    import torch
    from transformers import MistralConfig, MistralForCausalLM
    torch.manual_seed(615)
    if mixed:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        if not window:
            raise ValueError("mixed fixture needs a window")
    config = Qwen3Config if mixed else MistralConfig
    decoder = Qwen3ForCausalLM if mixed else MistralForCausalLM
    extra = dict(use_sliding_window=True,layer_types=["sliding_attention","full_attention"]) if mixed else {}
    cfg = config(vocab_size=32768, hidden_size=64, intermediate_size=128,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                        head_dim=16, max_position_embeddings=2048, sliding_window=window,
                        pad_token_id=0, tie_word_embeddings=False, **extra)
    dest.mkdir(parents=True, exist_ok=False)
    model = decoder(cfg).half().eval()
    model.save_pretrained(dest, safe_serialization=True)
    # Raw IDs only. The unused tokenizer file is part of the checkpoint hash.
    (dest/'tokenizer.json').write_text('{}')
    shutil.copyfile(inspect.getfile(decoder),dest/'definition.py')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--window',type=int)
    cli.add_argument("--mixed",action="store_true",help="alternate local and full Qwen3 layers")
    args = cli.parse_args()
    create(args.dest,args.window,args.mixed)
