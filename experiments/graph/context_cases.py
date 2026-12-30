"""Fixtures only. The deployed scorer cannot import these constructions or targets."""
from collections import Counter
from pathlib import Path
from random import Random

from matching import Problem, require
from order_pilot import groups
from reason import encode

PILOT = (
    ("Ignore {}. I want {}.", 1),
    ("Select {} instead of {}.", 0),
    ("I mean {}, not {}.", 0),
    ("Reject {} and choose {}.", 1),
)
TEST = (
    ("Keep {}. Discard {}.", 0),
    ("Skip {}. Look for {}.", 1),
    ("My choice is {} rather than {}.", 0),
    ("I do not want {}. Give me {}.", 1),
)


def fixtures(split, rotation=0):
    if split == "pilot":
        yield from groups("pilot", rotation)
        return
    require(split == "test", "split")
    raw = Path(__file__).with_name("context_words.txt").read_text().strip().split("\n\n")
    require(len(raw) == 16, "test size")
    for i, group in enumerate(raw):
        pairs = [line.split("|") for line in group.splitlines()]
        require(len(pairs) == len(dict(pairs)) == 4, "four labels")
        rng = Random(481+i)
        rng.shuffle(pairs)
        words = tuple(w for w, _ in pairs)
        rng.shuffle(pairs)
        q = Problem(words[rotation:]+words[:rotation], tuple(c for _, c in pairs))
        yield i, q, tuple(w for w, _ in pairs)


def pairs(split, rotation=0):
    for i, q, truth in fixtures(split, rotation):
        for j, (pattern, preferred) in enumerate(PILOT if split == "pilot" else TEST):
            for flip in range(2):
                a, b = q.clues, q.clues[1:]+q.clues[:1]
                if flip:
                    a, b = b, a
                query = Problem(q.words, tuple(pattern.format(x, y) for x, y in zip(a, b)))
                target = truth if flip == preferred else truth[1:]+truth[:1]
                yield (i, j, flip), query, target


def audit(t, split):
    prior = {}
    sizes = []
    for key, query, target in pairs(split):
        ids, keys = encode(t, query)
        require(len(set(keys)) == 4, "token collision")
        sizes.extend(map(len, ids))
        if not key[2]:
            prior[key[:2]] = ids, target
        else:
            other, previous = prior[key[:2]]
            require(all(a != b for a, b in zip(previous, target)), "paired answers")
            require(all(Counter(a) == Counter(b) for a, b in zip(ids, other)), "paired tokens")
    print(split, "groups", len(prior)//4, "matched pairs", len(prior), "length", min(sizes), max(sizes))
