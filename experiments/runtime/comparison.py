"""Compile a natural-language preference to a checked extrema operation."""
from math import isfinite

LABELS = (" A", " B", " C", " D")
PROBES = ((2, 8), (8, 2), (17, 43), (43, 17))


def check(value, why):
    if not value:
        raise ValueError(why)


def field(x, limit=128):
    check(isinstance(x, str) and x.strip() and x.isprintable() and len(x) <= limit, "invalid text field")
    return x


def preference(t, question, unit, pairs):
    field(question)
    field(unit, 40)
    texts = [f"Compare the measurements and choose A or B.\nA: {a} {unit}\nB: {b} {unit}\n"
             f"{question}\nAnswer:" for a, b in pairs]
    return packet(t, texts)


def packet(t, texts):
    ids = [t.encode(x, add_special_tokens=False).ids for x in texts]
    labels = [t.encode(x, add_special_tokens=False).ids for x in LABELS]
    check(len(ids) == 4 and all(0 < len(row) <= 64 for row in ids), "prompt bound")
    check(all(len(x) == 1 for x in labels), "label encoding")
    return ids, [x[0] for x in labels]


def role(t, question, unit):
    texts = []
    for i in range(4):
        left, right = ("smaller", "larger") if i % 2 == 0 else ("larger", "smaller")
        prompt = ("Which measured value is requested?" if i < 2 else
                  "Should we select a smaller or larger number?")
        texts.append(f"Unit: {field(unit,40)}. Question: {field(question)}\n{prompt}\n"
                     f"A: {left}\nB: {right}\nAnswer:")
    return packet(t, texts)


def contrast(scores):
    check(len(scores)==4 and all(len(x)==4 and all(map(isfinite, x)) for x in scores), "invalid scores")
    # Rows reverse the same choice. Subtraction cancels a constant label bias.
    diffs = [row[1] - row[0] for row in scores]
    return [(diffs[i]-diffs[i+1])/2 for i in (0, 2)]


def extreme(op, items):
    check(op in ("min", "max"), "unknown operation")
    check(isinstance(items, dict) and 2 <= len(items) <= 256, "2–256 items")
    check(all(field(k,64) and type(v) is int and abs(v)<=10**9 for k,v in items.items()), "item type")
    value = (min if op == "min" else max)(items.values())
    names = sorted(k for k,v in items.items() if v == value)
    check(all((v <= value if op == "max" else v >= value) for v in items.values()),
          "witness violation")
    return dict(status="tie" if len(names)>1 else "ok", winners=names, value=value, op=op)


def infer(t, score, question, unit):
    margins = contrast(score(*role(t, question, unit)))
    avg = sum(margins)/2
    sign = 1 if avg > 0 else -1
    accepted = abs(avg) >= 0.08 and min(x*sign for x in margins) >= -0.05
    return dict(status="inferred" if accepted else "uncertain",
                op=("max" if sign > 0 else "min") if accepted else None,
                margins=margins, question=question, unit=unit)


def apply(rule, items):
    if rule["status"] == "uncertain":
        return {"status":"uncertain", "op":None}
    out = extreme(rule["op"], items)
    out["intent"] = "inferred"
    return out
