"""Offline, post-hoc goal review. Only reads the frozen E31 and E32 records."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from statistics import mean

import qwen_layers as layers
import qwen_sensitivity as sens
from qwen_quant import trace


def evidence(stage):
    path = sens.ROOT.parents[1] / "results" / f"2026-12-22-qwen-{stage}.txt"
    lines = trace(path)
    print(path.name, next(line for line in lines if line.startswith("Source ")))
    return lines


def scores_without(lines, tag, omit):
    rows = {}
    for line in lines:
        if line.startswith(tag + ","):
            _, name, case, _, ref, guess, error, *_ = line.split(",")
            if case != omit:
                rows.setdefault(name, []).append((ref == guess, float(error)))
    return {m: sens.Score(sum(h for h, _ in v), sum(e for _, e in v) / len(v))
            for m, v in rows.items()}


def stability(probe, ranking):
    moves, scores = sens.scan(probe)
    options = sens.proposals(moves, scores)
    policy, _ = sens.rank(ranking, options)
    # Vary one split at a time. There are no ranking logits for unseen policies.
    for case in sens.histories(probe, "probe", 3):
        subset = scores_without(probe, "sense", case)
        nominated = sens.proposals(moves, subset)
        print("Omit", case, "locked policy still proposed", policy in nominated.values())
    for case in sens.histories(ranking, "rank", 4):
        subset = scores_without(ranking, "paired", case)
        winner = min(options, key=lambda m: (-subset[m].hits, subset[m].error, options[m]))
        print("Omit", case, "best proposal", winner, "hits vs E30",
              subset[winner].hits, subset["e30"].hits)


def audit(lines, reviewer, candidates):
    with redirect_stdout(StringIO()):
        _, texts, hits, errors = reviewer(lines)
    stops = Counter(line.split(",")[3] for line in lines if line.startswith("answer,"))
    print("Arithmetic stops", dict(stops))
    keys = errors["e30"].keys()
    prompts = sorted({case for case, _ in keys})
    for m in hits:
        full = sum(all(k in hits[m] for k in keys if k[0] == case) for case in prompts)
        print(m, "matches", len(hits[m]), "/", len(keys), "full", full, "/", len(prompts),
              "mean error", round(mean(errors[m].values()), 6))
    for m in candidates:
        gains, losses = hits[m] - hits["e30"], hits["e30"] - hits[m]
        lower = {k for k in keys if errors[m][k] < errors["e30"][k]}
        print(m, "vs E30 gains", sorted(gains), "losses", sorted(losses))
        print("Lower error total", len(lower), "gains", len(lower & gains),
              "losses", len(lower & losses), "same hit status", len(lower - gains - losses))
        for case in prompts:
            if ("e30", case) in texts and texts["e30", case] != texts[m, case]:
                print(case, "BF16/E30/" + m, *(texts[name, case] for name in ("bf16", "e30", m)))


if __name__ == "__main__":
    stability(evidence("sens-scan"), evidence("sens-rank"))
    audit(evidence("layers-held"), layers.held, ["e31"])
    audit(evidence("sens-held"), sens.held, ["e31", "e32"])
