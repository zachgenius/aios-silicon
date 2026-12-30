"""Finite typed expression search. No code generation or evaluation of source text."""
import operator
from itertools import product

from comparison import check


def dot_terms(a, b):
    check(len(a) == len(b), "unequal lengths")
    return [x*y for x, y in zip(a, b)]


# Signature, output, pure function. I = integer, V = integer vector, T = text.
OPS = {
    "abs": ("I", "I", abs), "neg": ("I", "I", operator.neg),
    "add": ("II", "I", operator.add), "sub": ("II", "I", operator.sub),
    "mul": ("II", "I", operator.mul), "min": ("V", "I", min),
    "max": ("V", "I", max), "count": ("V", "I", len), "sum": ("V", "I", sum),
    "sort": ("V", "V", sorted), "reverse": ("V", "V", lambda a: a[::-1]),
    "unique": ("V", "V", lambda a: list(dict.fromkeys(a))),
    "products": ("VV", "V", dot_terms),
    "above": ("VI", "V", lambda a, b: [x for x in a if x > b]),
    "scale": ("VI", "V", lambda a, b: [x*b for x in a]),
    "shift": ("VI", "V", lambda a, b: [x+b for x in a]),
    "lower": ("T", "T", str.lower), "upper": ("T", "T", str.upper),
    "strip": ("T", "T", str.strip), "flip": ("T", "T", lambda a: a[::-1]),
    "length": ("T", "I", len), "concat": ("TT", "T", operator.add),
}


def integer(x):
    return type(x) is int and abs(x) <= 10**12


def kind(x):
    if integer(x):
        return "I"
    if type(x) is list and len(x) <= 64 and all(map(integer, x)):
        return "V"
    if isinstance(x, str) and len(x) <= 256:
        return "T"
    raise ValueError("value bound or type")


def schema(row):
    check(type(row) is dict and 1 <= len(row) <= 3, "input size")
    check(all(type(k) is str and 0 < len(k) <= 32 and k.isidentifier() for k in row), "name")
    return {k: kind(v) for k, v in sorted(row.items())}


def candidates(types, limit):
    layers = [{k: [v for v in types if types[v] == k] for k in "IVT"}]
    for name, k in types.items():
        yield k, name
    size = len(types)
    for cost in (1, 2):
        layer = {k: [] for k in "IVT"}
        for op, (args, out, _) in OPS.items():
            for costs in product(range(cost), repeat=len(args)):
                if sum(costs) != cost-1:
                    continue
                pools = [layers[i][k] for i, k in zip(costs, args)]
                for operands in product(*pools):
                    size += 1
                    check(size <= limit, "search exhausted")
                    tree = (op, *operands)
                    layer[out].append(tree)
                    yield out, tree
        layers.append(layer)


def evaluate(tree, row, memo):
    if isinstance(tree, str):
        return row[tree]
    if memo is not None and tree in memo:
        return memo[tree]
    value = OPS[tree[0]][2](*(evaluate(t, row, memo) for t in tree[1:]))
    kind(value)
    if memo is not None:
        memo[tree] = value
    return value


class Program:
    def __init__(self, types, trees, tested):
        self.types, self.trees, self.tested = types, trees, tested
        slots = {}
        self.tape = []

        def emit(tree):
            if tree not in slots:
                if isinstance(tree, str):
                    instruction = (None, tree)
                else:
                    instruction = (OPS[tree[0]][2], [emit(t) for t in tree[1:]])
                slots[tree] = len(self.tape)
                self.tape.append(instruction)
            return slots[tree]

        self.outputs = [emit(t) for t in trees]

    def execute(self, row, optimized=True):
        check(schema(row) == self.types, "schema mismatch")
        if not self.outputs:
            return dict(status="no_match")
        try:
            if optimized:
                slots = []
                for fn, args in self.tape:
                    if fn is None:
                        value = row[args]
                    else:
                        value = fn(*(slots[i] for i in args))
                        kind(value)
                    slots.append(value)
                values = [slots[i] for i in self.outputs]
            else:
                values = [evaluate(tree, row, None) for tree in self.trees]
        except ValueError:
            return dict(status="undefined")
        if any(x != values[0] for x in values):
            return dict(status="ambiguous")
        return dict(status="ok", value=values[0])


def learn(examples, optimized=True, limit=4096):
    check(type(examples) is list and 1 <= len(examples) <= 16, "examples")
    check(all(type(e) is dict and set(e) == {"x", "y"} for e in examples), "example shape")
    types, target = schema(examples[0]["x"]), kind(examples[0]["y"])
    check(all(schema(e["x"]) == types and kind(e["y"]) == target for e in examples), "schema")
    caches = [{} if optimized else None for e in examples]
    survivors, tested = [], 0
    for out, tree in candidates(types, limit):
        if out != target:
            continue
        tested += 1
        try:
            if all(evaluate(tree, e["x"], cache) == e["y"] for e, cache in zip(examples, caches)):
                survivors.append(tree)
        except ValueError:
            continue
    return Program(types, survivors, tested)


def explicit(expr, row):
    types = schema(row)
    remaining = 32

    def parse(x):
        nonlocal remaining
        remaining -= 1
        check(remaining >= 0, "expression too large")
        if isinstance(x, str):
            check(x in types, "undeclared input")
            return types[x], x
        check(type(x) is list and x and type(x[0]) is str and x[0] in OPS, "operation")
        signature, out, _ = OPS[x[0]]
        check(len(x) == 1 + len(signature), "arity")
        args = [parse(a) for a in x[1:]]
        check(signature == "".join(k for k, _ in args), "type")
        return out, (x[0], *(t for _, t in args))

    return Program(types, [parse(expr)[1]], 1)
