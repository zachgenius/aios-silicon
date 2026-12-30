"""Recompute pooled medians and compare every request with the E101 tokens."""
import ast
import json
from perf_indexed import review
from pathlib import Path
def rows(kind):
    p=Path('results/2026-12-23-graph-index-'+kind+'.txt')
    text=p.read_text()
    assert text.endswith("Suite exit=0\n") and 'Clean working tree' in text
    return [json.loads(s[7:]) for s in text.splitlines() if s.startswith('sample ')]
q=rows('qwen3')+rows('reverse')
s=rows('stories')
review(q,'qwen3',[[0,1],[2,3]])
review(s,'stories',[[0,1]])
refs=[ast.literal_eval(x.split(" ",3)[3]) for x in Path("results/2026-12-23-graph-index-linked.txt").read_text().splitlines() if x.startswith("length 5 12 ")]
italy=ast.literal_eval(next(x.split("expected ")[1] for x in Path("results/2026-12-23-graph-index-text.txt").read_text().splitlines() if x.startswith("prompt ")))
assert len(refs)==6
for data,answers in ((q,refs[3:5]+[italy]),(s,refs[:2])):
    for r in data: assert r['ids']==answers[r['prompt']]
print("PASS E101 reference IDs",len(q)+len(s))
