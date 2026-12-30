"""Offline label compiler and fresh-process deployment checks."""
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from lexicon import FORMAT, Lexicon
from matching import cases, require
from reason import PIN, verify
from reverse_table import compile_lexicon, timed


def publish(root, dest, words):
    require(isinstance(words, list) and 4 <= len(words) <= 64 and
            all(isinstance(w, str) and w.isascii() and w.isalpha() and w.islower() for w in words)
            and len(words) == len(set(words)), "expected 4-64 distinct lowercase English labels")
    require(not dest.exists(), "output exists")
    t = verify(root)
    table = compile_lexicon(t, root, set(words))
    meta = dict(format=FORMAT, words=sorted(words), deployment=PIN)
    with ZipFile(dest, "x") as f:
        f.writestr("index.json", json.dumps(meta, sort_keys=True))
        f.write(root / "tokenizer.json", "tokenizer.json")
        for key, data in table.items():
            f.writestr(f"{key}.f32", data)
    print("package", dest, "bytes", dest.stat().st_size)
    return t, table


def test(root):
    groups = list(cases("fresh"))
    words = sorted({w for _, q, _ in groups for w in q.words})
    with TemporaryDirectory(dir="build/capture") as stage:
        tmp = Path(stage).resolve()
        dest = tmp / "answers.zip"
        t, table = publish(root, dest, words)
        start = perf_counter()
        lex = Lexicon(dest)
        print("load_ms", (perf_counter()-start)*1000)
        require(lex.rows.keys() == table.keys() and all(
            lex.rows[k].cast("B") == v.cast("B") for k, v in table.items()), "score bytes")
        inputs, expected, times = [], [], []
        correct = 0
        for _, q, truth in groups:
            inputs.append(dict(words=q.words, clues=q.clues))
            path, _ = timed(t, q, "reverse", table, {})
            expected.append([q.words[i] for i in path])
            start = perf_counter()
            actual = lex.answer(q.words, q.clues)
            times.append((perf_counter()-start)*1000)
            require(actual == expected[-1], "package disagreement")
            correct += int(path == truth)
        print("fresh", correct, "of", len(groups), "median_ms", median(times))
        require(correct == 15, "E469 regression")
        words, clues = inputs[0].values()
        invalid = [dict(words=w, clues=c) for w, c in [
            (words[:3], clues), ([words[0]]*4, clues), (["unknown"]*4, clues),
            (words, [""]*4), (words, [" test"*100]*4), (words, ["Exclude unknown. Foo"]*4),
            (words, [f"Exclude {words[0]}. Test"]*4)]]
        changed = list(clues)
        changed[0] = "Exclude " + expected[0][0] + ". " + clues[0]
        wire = inputs + invalid + [dict(words=words, clues=changed), inputs[0]]
        for file in ("matching.py", "lexicon.py"):
            shutil.copyfile(Path(__file__).with_name(file), tmp/file)
        p = subprocess.run([sys.executable, "-B", tmp/"lexicon.py", dest], cwd=tmp,
                           input="".join(json.dumps(q)+"\n" for q in wire), capture_output=True,
                           text=True, timeout=15, check=True)
        replies = list(map(json.loads, p.stdout.splitlines()))
        require(len(replies) == len(wire) and all(r == {"answer": a}
                for r, a in zip(replies, expected)), "fresh worker")
        require(all("error" in r for r in replies[len(inputs):-2]), "invalid requests")
        require(replies[-2]["answer"][0] != expected[0][0] and replies[-1] == replies[0], "isolation")
        print("PASS 64 rows exact, 16 requests, 7 invalid, forced exclusion and replay")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2:] == ["--test"]:
        test(root)
    else:
        require(len(sys.argv) == 4, "build_lexicon.py IMAGE OUTPUT LABELS.json")
        publish(root, Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()))
