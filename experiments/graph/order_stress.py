"""Out-of-grammar diagnostic. An explicit pair of candidate names is order-sensitive."""
from collections import Counter
from pathlib import Path
import sys

from matching import require
from order_accept import invoke
from order_pilot import groups


def challenge(dest, guarded):
    requests, targets = [], []
    for i, q, truth in groups("test"):
        a = truth
        b = a[1:] + a[:1]
        for left, right in ((a, b), (b, a)):
            clues = [f"first of {x} and {y}" for x, y in zip(left, right)]
            requests.append(dict(words=q.words, clues=clues))
            targets.append(list(left))
    for policy in ("table", "route", "full"):
        replies = invoke(dest, requests, policy)
        routes = Counter(r["route"] for r in replies)
        exact = [r["answer"] == t for r, t in zip(replies, targets)]
        both = sum(a and b for a, b in zip(exact[::2], exact[1::2]))
        changes = sum(x["answer"] != y["answer"] for x, y in zip(replies[::2], replies[1::2]))
        print(policy, "routes", dict(routes), "exact/32", sum(exact), "both/16", both, "changed", changes)
        if guarded:
            if policy == "table":
                require(all(r["status"] == "needs_model" for r in replies), "unsafe offline choice")
            else:
                require(routes["decoder"] == 32, "expected full context")
        for i, (r, target) in enumerate(zip(replies, targets)):
            print(policy, i, r["status"], r["answer"], target)


if __name__ == "__main__":
    challenge(Path(sys.argv[1]).resolve(), sys.argv[2:] == ["--guarded"])
