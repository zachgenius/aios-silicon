"""Runtime for a compiled four-way lexicon. No checkpoint, model process or GPU."""
from hashlib import sha256
import json
import sys
from zipfile import ZipFile

from tokenizers import Tokenizer

from matching import N, Problem, legal, require, solve

VOCAB = 151936
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
FORMAT = "aios.reverse.qwen3.v1"


def prepare(t, q):
    ids = lambda text: t.encode(" " + text, add_special_tokens=False).ids
    words = [ids(w) for w in q.words]
    require(all(len(w) == 1 for w in words), "single token")
    return [ids(clue.lower()) for clue in q.clues], [x[0] for x in words]


def reverse(table, ids, options):
    return [[sum(table[w][token] for token in row) for w in options] for row in ids]


def constraints(q):
    clues, banned = [], []
    for clue in q.clues:
        if clue.startswith("Exclude "):
            word, sep, clue = clue[8:].partition(". ")
            require(sep and clue and word in q.words and not clue.startswith("Exclude "), "exclusion")
            banned.append(q.words.index(word))
        else:
            banned.append(-1)
        clues.append(clue)
    return Problem(q.words, tuple(clues)), tuple(banned)


class Lexicon:
    def __init__(self, path):
        require(sys.byteorder == "little", "little endian required")
        with ZipFile(path) as f:
            info = json.loads(f.read("index.json"))
            require(info["format"] == FORMAT, "format")
            raw = f.read("tokenizer.json")
            require(sha256(raw).hexdigest() == TOKENIZER, "tokenizer")
            self.tokenizer = Tokenizer.from_str(raw.decode())
            self.words = frozenset(info["words"])
            require(4 <= len(self.words) == len(info["words"]) <= 64, "label count")
            self.rows = {}
            for word in self.words:
                ids = self.tokenizer.encode(" " + word, add_special_tokens=False).ids
                require(len(ids) == 1 and ids[0] not in self.rows, "ambiguous label")
                data = f.read(f"{ids[0]}.f32")
                require(len(data) == 4*VOCAB, "score row")
                self.rows[ids[0]] = memoryview(data).cast("f")

    def answer(self, words, clues):
        require(isinstance(words, (tuple, list)) and isinstance(clues, (tuple, list))
                and len(words) == len(clues) == N, "need four words and four clues")
        require(all(isinstance(w, str) and w in self.words for w in words)
                and len(set(words)) == N, "unavailable or duplicate label")
        require(all(isinstance(c, str) and c.strip() and len(c) <= 1024 for c in clues), "invalid clue")
        clean, banned = constraints(Problem(tuple(words), tuple(clues)))
        ids, keys = prepare(self.tokenizer, clean)
        require(all(0 < len(x) <= 64 for x in ids), "clue token limit")
        path = solve(reverse(self.rows, ids, keys), "exact", banned)
        require(legal(path) and all(i != j for i, j in zip(path, banned)), "constraint")
        return [words[i] for i in path]


if __name__ == "__main__":
    require(len(sys.argv) == 2, "lexicon.py FILE < requests.jsonl")
    index = Lexicon(sys.argv[1])
    for line in sys.stdin:
        try:
            q = json.loads(line)
            print(json.dumps({"answer": index.answer(q["words"], q["clues"])}), flush=True)
        except (ValueError, KeyError, TypeError) as error:
            print(json.dumps({"error": str(error)}), flush=True)
