"""Original checkpoint fixture. No local layer equations or cache layout."""
from hashlib import file_digest
from pathlib import Path
import torch
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForCausalLM
from hybrid_build import compile_lm
from ir import check

SOURCE = Path("models/qwen35")
REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
PROMPTS = ("The capital of Italy is","The capital of Japan is")


def original():
    print("Qwen/Qwen3.5-0.8B-Base",REVISION)
    for file,digest in [
        ("config.json","b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"),
        ("tokenizer.json","fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"),
        ("model.safetensors-00001-of-00001.safetensors","c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c")]:
        with (SOURCE/file).open("rb") as f:
            check(file_digest(f,"sha256").hexdigest()==digest,"source mismatch "+file)
        print(file,digest)
    cfg = AutoConfig.from_pretrained(SOURCE,local_files_only=True,trust_remote_code=False).get_text_config()
    model,info = AutoModelForCausalLM.from_pretrained(SOURCE,config=cfg,dtype=torch.float32,
        attn_implementation="eager",local_files_only=True,trust_remote_code=False,
        use_safetensors=True,output_loading_info=True)
    print("loading diagnostics",{k:len(v) for k,v in info.items()})
    check(not any(info.values()),"incomplete text weights")
    return model.eval()


def main(replay=False,*,destination=None):
    torch.set_num_threads(4)
    model = original()
    tokenizer = Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    prompts = [tokenizer.encode(s,add_special_tokens=False).ids for s in PROMPTS]
    print("prompts",prompts)
    order = [(0,1),(1,1),(0,0),(1,0),(0,1),(1,0),(0,0),(1,1)]
    order += [(r,0) for _ in range(11) for r in range(2)]
    predictions = compile_lm(model,SOURCE,prompts,order,destination or ("vector" if replay else "original"),replay=replay)
    for s,ids,out in zip(PROMPTS,prompts,predictions):
        print(s,repr(tokenizer.decode(out[len(ids)-1:])))


if __name__=="__main__":
    main()
