"""Session-local contextual evidence, independent of the fixture generator."""
from collections import OrderedDict
from hashlib import sha256
import json
import re

from context_factor import decide, factor, probe_ids
from matching import Problem, require


class Context:
    """Cache an operator decision only, never request-specific labels or assignments."""
    def __init__(self, t, score, *, compact=False, limit=32):
        require(type(limit) is int and 0 <= limit <= 32, "frame limit")
        self.t, self.score, self.compact, self.limit = t, score, compact, limit
        self.entries = OrderedDict()
        self.probes = self.hits = self.uncertain = 0

    def __call__(self, q):
        if any(len(set(re.findall("[a-z]+", c.lower())).intersection(q.words)) > 1 for c in q.clues):
            return None
        split = factor(q.clues)
        if split is None:
            return None
        key = sha256(json.dumps(split.frame).encode()).digest()
        if key in self.entries:
            self.hits += 1
            side = self.entries[key]
            self.entries.move_to_end(key)
            route = "reuse"
        else:
            if self.score is None:
                return None
            try:
                ids, words = probe_ids(self.t, split, self.compact)
            except ValueError:
                return None
            self.probes += 1
            side, (a, b) = decide(self.score(ids, words))
            # Both word pairs must agree. Treat small mean contrast as uncertain.
            if a*b <= 0 or abs((a+b)/2) < 0.15:
                self.uncertain += 1
                side = None
            if self.limit:
                self.entries[key] = side
                if len(self.entries) > self.limit:
                    self.entries.popitem(last=False)
            route = "probe"
        if side is None:
            return None
        return Problem(q.words, split.columns[side]), route
