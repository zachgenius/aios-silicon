"""Policy invariants using deterministic fake probes and real pilot scoring."""
from pathlib import Path
import sys

from assignment_router import reason
from context_cases import pairs
from context_factor import OTHER, factor
from context_router import Context
from lexicon import Lexicon
from matching import Problem, require
from panel import packed
from reason import worker
from reverse_table import compile_lexicon


def tests(t, table, samples):
    def fake(x, w):
        return [[float(j == i) for j in range(4)] for i in range(4)]

    a = samples[0][1]
    b = samples[1][1]
    vocab = ("car", "tea", "sun", "cat")
    clash = Problem(vocab, tuple(f"first of {w} and {vocab[OTHER[i]]}" for i, w in enumerate(vocab)))
    op = Context(t, fake, limit=1)
    require(op(clash) is None and op.probes == 0, "competing labels")
    split = factor(a.clues)
    require(split and all(split.render(*p) == c for p,c in zip(zip(*split.columns), a.clues)), "round trip")
    require(op(a)[0].clues == op(b)[0].clues[3:] + op(b)[0].clues[:3], "answer leaked")
    require(op.probes == 1 and op.hits == 2, "reuse")
    op(samples[2][1])
    op(a)
    require(op.probes == 3 and len(op.entries) == 1, "bounded eviction")
    for invalid in (("same",)*4, ("one", "two", "three", "four"),
                    ("x"*257,)*4, a.clues[:3], a.clues[:3]+("unrelated",)):
        require(factor(invalid) is None, "unexpected factor")
    for bias in (0.0, 0.01, -1.0):
        def conflict(x, w):
            return [[(1 if i < 2 and bias == -1 else bias)*v for v in row]
                    for i, row in enumerate(fake(x,w))]
        weak = Context(t, conflict)
        require(reason(t, table, a, context=weak).status == "needs_model", "unverified guess")
        require(reason(t, table, a, scorer=fake, context=weak).route == "decoder", "fallback")
        require(weak.probes == weak.hits == weak.uncertain == 1, "negative decision reuse")
    require(reason(t, table, a, [("before", a.words[0], a.words[0])],
                   context=op).status == "infeasible" and op.probes == 3, "infeasible probe")
    require(reason(t, {}, a, scorer=fake, context=op).route == "decoder" and op.probes == 3, "missing labels")
    print("PASS lossless split, fresh spans, bounded reuse, bad inputs, competing labels, uncertainty and fallback")


if __name__ == "__main__":
    root, pkg = (Path(x).resolve() for x in sys.argv[1:])
    t = Lexicon(pkg/"answers.zip").tokenizer
    samples = list(pairs("pilot"))
    table = compile_lexicon(t, root, {w for _,q,_ in samples for w in q.words})
    tests(t, table, samples)
    with worker([pkg/"gpu/panel"]) as p:
        score = lambda x,w: packed(p,x,w)
        op = Context(t, score)
        good = 0
        for key, q, truth in samples:
            result = reason(t, table, q, scorer=score, context=op)
            good += result.answer == truth
        print("pilot correct", good, "probes", op.probes, "hits", op.hits, "uncertain", op.uncertain)
        require((good, op.probes, op.hits) == (56, 4, 60), "pilot regression")
