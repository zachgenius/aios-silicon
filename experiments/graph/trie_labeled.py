"""Additional labeled workloads after discovering the synthetic panels' label bias."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "runtime"))
from branch_engine import checked
from matching import require
from panel_bench import external, CONTROL
from reason import verify
from trie_bench import run

GROUPS = [
    ("Rome Paris Berlin London", ["The capital of Italy is", "The capital of France is",
                                  "The capital of Germany is", "The capital of England is"]),
    ("red blue green black", ["A ripe tomato is usually", "A clear daytime sky is usually",
                             "Fresh grass is usually", "Coal is usually"]),
    ("hot cold big small", ["The opposite of cold is", "The opposite of hot is",
                           "The opposite of small is", "The opposite of big is"]),
    ("cat dog cow bird", ["The pet that says meow is a", "The pet that barks is a",
                         "The farm animal that moos is a", "An animal with feathers is a"]),
    ("north south east west", ["A compass needle points to magnetic", "The opposite of north is",
                              "The sun rises in the", "The sun sets in the"]),
    ("gold silver iron copper", ["The chemical symbol Au stands for", "The chemical symbol Ag stands for",
                               "The chemical symbol Fe stands for", "The chemical symbol Cu stands for"]),
]


def labeled(t):
    panels, labels = [], []
    for g,(names,questions) in enumerate(GROUPS):
        words = names.split()
        for i,style in enumerate(("raw","answer","list","context")):
            shift = (i+g)%4
            keys = words[shift:]+words[:shift]
            options = [t.encode(" "+k,add_special_tokens=False).ids for k in keys]
            require(all(len(x)==1 for x in options), "single-token targets")
            rows, targets = [], []
            for j in range(4):
                index = (j+2*i+g)%4
                q = questions[index]
                prefix = ("", "Complete the sentence with one word.\n",
                          "Choose one of: "+", ".join(keys)+".\n",
                          "A student is studying for a quiz. Help with the following question. "
                          "Answer using a single English word from this list: "+", ".join(keys)+".\n")[i]
                ids = t.encode(prefix+q,add_special_tokens=False).ids
                require(0<len(ids)<=64,"prompt bounds")
                rows.append(ids)
                targets.append(keys.index(words[index]))
            labels.append(targets)
            panels.append((style,rows,[x[0] for x in options]))
    return panels,labels


if __name__ == "__main__":
    image, package, candidate = (Path(x).resolve() for x in sys.argv[1:])
    tokenizer = verify(image)
    with TemporaryDirectory(dir="build/capture") as tmp:
        control = external(Path(tmp).resolve())
        run(tokenizer, {"original":[package/"gpu/panel"],"llama_shared":[control,"shared",CONTROL],
                        "llama_trie":[control,"trie",CONTROL],"selected":checked(candidate)},
            fresh=True,labeled=labeled(tokenizer))
    print("PASS exact native scores on 24 labeled panels in both orders")
