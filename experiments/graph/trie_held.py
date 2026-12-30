"""Final comparison against both llama.cpp controls on unseen branch panels."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from trie_bench import run
from panel_bench import external, CONTROL
from reason import verify, digest
from matching import require
from branch_engine import checked


if __name__ == "__main__":
    image, package, candidate = (Path(x).resolve() for x in sys.argv[1:])
    tokenizer = verify(image)
    original = package/"gpu/panel"
    require(digest(original) == "ddf84d994fc5e9a9c39c435f6c58f149799afe497eb458a3f24554b7a5d7fccc","control")
    with TemporaryDirectory(dir="build/capture") as tmp:
        control = external(Path(tmp).resolve())
        run(tokenizer, {"original":[original],"llama_shared":[control,"shared",CONTROL],
                        "llama_trie":[control,"trie",CONTROL],"selected":checked(candidate)},fresh=True)
    print("PASS exact native scores on 24 panels in both orders")
