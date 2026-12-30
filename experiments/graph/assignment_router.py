"""Evidence routing for a bounded four-way request. No access to fixture labels."""
from dataclasses import dataclass
from math import isfinite

from lexicon import prepare, reverse
from matching import require
from program import compile_plan, replay
from reason import encode


@dataclass(frozen=True)
class Result:
    status: str
    route: str = "none"
    answer: tuple = ()
    initial: tuple = ()
    paths: int = 0


def reason(t, table, problem, steps=(), policy="route", scorer=None, *, context=None):
    require(policy in ("symbolic", "table", "route", "full"), "policy")
    try:
        plan = compile_plan(problem, steps)
    except (ValueError, TypeError):
        return Result("unsupported")
    paths = plan.paths()
    if not paths:
        return Result("infeasible")
    if len(paths) == 1:
        chosen, route = paths[0], "deduced"
    else:
        if policy == "symbolic":
            return Result("ambiguous", paths=len(paths))
        try:
            ids, keys = prepare(t, plan.clean)
        except ValueError:
            return Result("unsupported", paths=len(paths))
        if len(set(keys)) != 4 or any(not 0 < len(x) <= 64 for x in ids):
            return Result("unsupported", paths=len(paths))
        needs_model = plan.contextual or not all(k in table for k in keys)
        reduced = None
        if (context is not None and policy == "route" and plan.contextual
                and all(k in table for k in keys)):
            reduced = context(plan.clean)
        if reduced is not None:
            subset, route = reduced
            spans, _ = prepare(t, subset)
            scores = reverse(table, spans, keys)
        elif policy == "full" or needs_model:
            if policy == "table" or scorer is None:
                return Result("needs_model", paths=len(paths))
            try:
                prompts, keys = encode(t, plan.clean)
            except ValueError:
                return Result("unsupported", paths=len(paths))
            scores = scorer(prompts, keys)
            route = "decoder"
        else:
            scores = reverse(table, ids, keys)
            route = "table"
        require(len(scores) == 4 and all(len(row) == 4 and all(map(isfinite, row))
                                       for row in scores), "score matrix")
        values = [sum(scores[i][j] for i, j in enumerate(p)) for p in paths]
        highest = max(values)
        if values.count(highest) != 1:
            return Result("tie", route, paths=len(paths))
        chosen = paths[values.index(highest)]
    initial = tuple(problem.words[j] for j in chosen)
    answer = plan.finish(chosen)
    require(replay(problem.words, initial, steps) == answer, "invalid witness")
    return Result("ok", route, answer, initial, len(paths))
