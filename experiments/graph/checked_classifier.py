"""Hold out an installed sequence classifier using its own text preprocessing."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from transformers import AutoTokenizer
from compile_checked import compile_checked
from checked_holdout import digest
from ir import check


if __name__=="__main__":
    source=Path(sys.argv[1])
    for file in ("config.json","model.safetensors","tokenizer_config.json","vocab.txt"):
        print(file,digest(source/file))
    tok=AutoTokenizer.from_pretrained(str(source),local_files_only=True,trust_remote_code=False)
    texts=["I loved this film.","I hated this film.","A good movie.","A very bad movie indeed."]
    with TemporaryDirectory(dir="build/capture") as tmp:
        files=[]
        for i,text in enumerate(texts):
            encoded=tok(text,return_tensors="np",padding="max_length",max_length=9)
            ids=encoded["input_ids"].astype(np.int64)
            mask=encoded["attention_mask"].astype(np.int64)
            print(text,ids.tolist(),mask.tolist())
            check(ids.shape==mask.shape==(1,9) and 0<mask.sum()<9,"padded sequence")
            files.append(Path(tmp)/f"{i}.npz")
            np.savez(files[-1],input_ids=ids,attention_mask=mask)
        compile_checked(source,Path(sys.argv[2]),files[:2],files[2:])
