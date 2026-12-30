"""One-to-one answer assignment from independent evidence. Labels stay in the evaluator."""
import itertools
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from random import Random

N = 4
INDICES = tuple(range(N))


@dataclass(frozen=True)
class Problem:
    words: tuple
    clues: tuple

    def prompts(self):
        header = ("Choose the best single word from this list: " + ", ".join(self.words)
                  + ".\nRead the clue carefully and answer with the matching word.\nClue: ")
        return [header + clue + "\nThe answer is" for clue in self.clues]


def cases(split, rotation=0):
    groups = []
    for name in ("matching.txt", "matching_fresh.txt"):
        groups.extend(Path(__file__).with_name(name).read_text().strip().split("\n\n"))
    require(len(groups) == 40, "group count")
    for i in {"pilot": range(8), "held": range(8, 24), "fresh": range(24, 40)}[split]:
        pairs = [line.split("|") for line in groups[i].splitlines()]
        assert len(pairs) == len(dict(pairs)) == N
        rng = Random(460 + i)
        rng.shuffle(pairs)
        words = tuple(w for w, _ in pairs)
        words = words[rotation:] + words[:rotation]
        rng.shuffle(pairs)
        yield i, Problem(words, tuple(c for _, c in pairs)), tuple(words.index(w) for w, _ in pairs)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def lexical(problem):
    return [[int(w in re.findall("[a-z]+", clue.lower())) for w in problem.words]
            for clue in problem.clues]


def legal(path):
    return tuple(sorted(path)) == INDICES


def solve(rows, mode, banned=(-1,) * N):
    require(len(banned) == N and all(-1 <= j < N for j in banned) and
            (mode == "exact" or max(banned) == -1), "constraint shape")
    require(len(rows) == N and all(len(row) == N and all(map(math.isfinite, row))
                                  for row in rows), "invalid score matrix")
    if mode == "local":
        return tuple(max(INDICES, key=row.__getitem__) for row in rows)
    if mode == "greedy":
        path = [None] * N
        for _, i, j in sorted((-rows[i][j], i, j) for i in INDICES for j in INDICES):
            if path[i] is None and j not in path:
                path[i] = j
        return tuple(path)
    require(mode == "exact", "unknown policy")

    @lru_cache(None)
    def best(mask):
        i = mask.bit_count()
        if i == N:
            return 0, ()
        winner = None
        for j in INDICES:
            if j == banned[i] or mask & (1 << j):
                continue
            tail = best(mask | (1 << j))
            if tail is None:
                continue
            score, suffix = tail
            candidate = rows[i][j] + score, (j,) + suffix
            if winner is None or candidate[0] > winner[0]:
                winner = candidate
        return winner

    optimum = best(0)
    require(optimum is not None, "infeasible")
    return optimum[1]


def evaluate(path, truth):
    return int(legal(path)), int(path == truth), sum(a == b for a, b in zip(path, truth))


def test():
    rng = Random(460)
    for _ in range(1000):
        rows = [[rng.randint(-5, 5) for _ in INDICES] for _ in INDICES]
        expected = max(itertools.permutations(INDICES),
                       key=lambda p: sum(rows[i][j] for i, j in enumerate(p)))
        require(solve(rows, "exact") == expected, "exhaustive optimum or tie")
        require(legal(solve(rows, "greedy")), "greedy")
        banned = tuple(rng.randrange(-1, N) for _ in INDICES)
        paths = [p for p in itertools.permutations(INDICES) if all(a != b for a, b in zip(p, banned))]
        if paths:
            expected = max(paths, key=lambda p: sum(rows[i][j] for i, j in enumerate(p)))
            require(solve(rows, "exact", banned) == expected, "constrained optimum")
    try:
        solve(rows, "exact", (0,)*N)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted infeasible constraints")
    print("constrained enumeration and infeasible set checked")
    for rows in ([], [[0] * 3] * N, [[float("nan")] * N] * N, [[float("inf")] * N] * N):
        try:
            solve(rows, "exact")
        except ValueError:
            continue
        raise AssertionError("accepted invalid scores")
    print("1000 exhaustive comparisons including ties, 4 invalid matrices rejected")
    for split in ("pilot", "held"):
        scores = []
        for i, problem, truth in cases(split):
            require(legal(truth), "fixture")
            scores.append(evaluate(solve(lexical(problem), "exact"), truth))
        print(split, len(scores), "lexical legal/exact/items", *map(sum, zip(*scores)))


if __name__ == "__main__":
    test()
