"""Four-slot program compiler. Facts apply at the exact point where they appear."""
from dataclasses import dataclass
from itertools import permutations
import re

from matching import INDICES, Problem, require

PATHS = tuple(permutations(INDICES))
ALL = (1 << len(PATHS)) - 1
AT = tuple(tuple(sum(1 << k for k, p in enumerate(PATHS) if p[i] == j)
                 for j in INDICES) for i in INDICES)
CHOICE = re.compile(r"Pick ([a-z]+(?: [a-z]+)*) rather than ([a-z]+(?: [a-z]+)*)\.")


@dataclass(frozen=True)
class Plan:
    clean: Problem
    slots: tuple
    mask: int
    contextual: bool

    def paths(self):
        return tuple(p for k, p in enumerate(PATHS) if self.mask >> k & 1)

    def finish(self, initial):
        return tuple(self.clean.words[initial[j]] for j in self.slots)


def selection(clue):
    # Only a single, explicit contrast is safe to eliminate here.
    match = CHOICE.fullmatch(clue)
    if match and clue.count(" rather than ") == 1:
        return match[1], False
    # Other clauses, punctuation and polarity cues need contextual scoring.
    simple = re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){0,11}", clue)
    special = {"not", "except", "never", "without", "rather", "instead", "than",
               "before", "after", "pick", "exclude", "ignore", "only", "no", "or"}
    return clue, not simple or bool(special.intersection(clue.lower().split()))


def compile_plan(q, steps):
    require(len(q.words) == len(q.clues) == 4 and len(set(q.words)) == 4, "four distinct words")
    require(all(isinstance(w, str) and re.fullmatch("[a-z]{1,48}", w) for w in q.words), "word")
    require(all(isinstance(x, str) and 0 < len(x) <= 256 and x.strip() for x in q.clues), "clue")
    require(isinstance(steps, (list, tuple)) and len(steps) <= 32, "program length")
    selected = [selection(c) for c in q.clues]
    clean = Problem(tuple(q.words), tuple(x for x, _ in selected))
    slots = list(INDICES)
    mask = ALL

    def slot(x):
        require(type(x) is int and x in INDICES, "slot")
        return slots[x]

    def label(x):
        require(x in q.words, "unknown word")
        return q.words.index(x)

    for step in steps:
        require(isinstance(step, (list, tuple)) and len(step) == 3, "instruction")
        op, a, b = step
        if op == "swap":
            slots[a], slots[b] = slot(b), slot(a)
        elif op in ("at", "exclude"):
            bitset = AT[slot(a)][label(b)]
            mask &= bitset if op == "at" else ALL ^ bitset
        elif op == "before":
            first, second = label(a), label(b)
            left = valid = 0
            for source in slots:
                valid |= left & AT[source][second]
                left |= AT[source][first]
            mask &= valid
        else:
            raise ValueError("unsupported instruction")
    # A bag of tokens cannot decide between two candidate names by role.
    # Do this after exact choice reduction, before any online token scoring.
    competing = any(len(set(text.lower().split()).intersection(clean.words)) > 1
                    for text in clean.clues)
    return Plan(clean, tuple(slots), mask, competing or any(flag for _, flag in selected))


def replay(words, start, steps):
    """Check a witness by moving the actual words forward, without using the masks."""
    state = list(start)
    require(sorted(state) == sorted(words), "invalid initial assignment")
    for op, a, b in steps:
        if op == "swap":
            state[a], state[b] = state[b], state[a]
        elif op == "at" and state[a] != b:
            return None
        elif op == "exclude" and state[a] == b:
            return None
        elif op == "before" and state.index(a) >= state.index(b):
            return None
        elif op not in ("at", "exclude", "before"):
            raise ValueError("unsupported instruction")
    return tuple(state)
