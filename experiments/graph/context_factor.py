"""Factor parallel contrasts without access to the task generator or answers."""
from dataclasses import dataclass
import math
import re

from matching import Problem, require
from reason import encode

# Pairwise substitutions in both orders cancel a constant preference for a noun.
PROBES = ("cat", "car", "sun", "tea")
OTHER = (1, 0, 3, 2)
SPAN = re.compile(r"[A-Za-z]+(?: [A-Za-z]+){0,11}")


@dataclass(frozen=True)
class Contrast:
    frame: tuple
    columns: tuple

    def render(self, left, right):
        before, between, after = self.frame
        return before + left + between + right + after


def factor(clues):
    """Find a unique literal frame with the same four phrases in each column."""
    if len(clues) != 4 or any(not isinstance(x, str) or len(x) > 256 for x in clues):
        return None
    tokens = [list(re.finditer("[A-Za-z]+", s)) for s in clues]
    if any(not 2 <= len(row) <= 32 for row in tokens):
        return None
    # Try only whole phrase boundaries. Punctuation and case stay in the key.
    first = clues[0]
    matches = []
    for left in tokens[0]:
        prefix = first[:left.start()]
        if not all(s.startswith(prefix) for s in clues):
            break
        for right in reversed(tokens[0]):
            suffix = first[right.end():]
            if not all(s.endswith(suffix) for s in clues):
                break
            pieces = [s[len(prefix):len(s)-len(suffix)] for s in clues]
            if any(not x or not x[0].isalpha() or not x[-1].isalpha() for x in pieces):
                continue
            # Each field is a phrase. All four rows must share a literal separator.
            parts = list(re.finditer("[A-Za-z]+", pieces[0]))
            for i, a in enumerate(parts[:-1]):
                if not SPAN.fullmatch(pieces[0][:a.end()]):
                    break
                for b in parts[i+1:]:
                    sep = pieces[0][a.end():b.start()]
                    if len(sep.strip()) == 0 or not all(x.count(sep) == 1 for x in pieces):
                        continue
                    columns = tuple(zip(*(x.split(sep) for x in pieces)))
                    x, y = columns
                    if (len(set(x)) != 4 or set(x) != set(y) or any(u == v for u,v in zip(x,y))
                            or not all(SPAN.fullmatch(u) for u in x)):
                        continue
                    if not any(c.isalpha() for c in prefix+sep+suffix):
                        continue
                    candidate = Contrast((prefix, sep, suffix), columns)
                    if candidate not in matches:
                        matches.append(candidate)
                    if len(matches) > 16:
                        return None
    if not matches:
        return None
    # Common leading or trailing words can belong to every phrase. Retain
    # the largest phrases only when every narrower reading preserves both
    # the row permutation and the same affix across all eight occurrences.
    def contains(wide, narrow):
        a, b = wide.columns
        c, d = narrow.columns
        if [b.index(x) for x in a] != [d.index(x) for x in c]:
            return False
        surrounds = set()
        for full, part in zip(a+b, c+d):
            if full.count(part) != 1:
                return False
            before, _, after = full.partition(part)
            if (before and not before.endswith(" ")) or (after and not after.startswith(" ")):
                return False
            surrounds.add((before, after))
        return len(surrounds) == 1

    winners = [x for x in matches if all(x == y or contains(x, y) for y in matches)]
    return winners[0] if len(winners) == 1 else None


def probe_ids(t, contrast, compact=False):
    clues = tuple(contrast.render(word, PROBES[OTHER[i]]) for i, word in enumerate(PROBES))
    probe = Problem(PROBES, clues)
    if not compact:
        return encode(t, probe)
    ids = [t.encode(x+"\nAnswer:", add_special_tokens=False).ids for x in clues]
    keys = [t.encode(" "+w, add_special_tokens=False).ids for w in PROBES]
    require(all(0 < len(x) <= 16 for x in ids) and all(len(w) == 1 for w in keys), "compact bounds")
    return ids, [w[0] for w in keys]


def decide(rows):
    require(len(rows) == 4 and all(len(row) == 4 and all(map(math.isfinite, row)) for row in rows),
            "role scores")
    delta = [row[i] - row[OTHER[i]] for i, row in enumerate(rows)]
    margins = (sum(delta[:2])/2, sum(delta[2:])/2)
    return int(sum(margins) < 0), margins
