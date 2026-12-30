"""Compare two possible model-derived decision compilers on pilots only."""
from pathlib import Path
import sys
from time import perf_counter

from comparison import PROBES, contrast, preference, role
from fixtures import PILOT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"graph"))
from panel import packed
from reason import verify, worker


if __name__ == "__main__":
    root, pkg = (Path(x).resolve() for x in sys.argv[1:])
    t = verify(root)
    with worker([pkg/"gpu/panel"]) as p:
        for q, unit, wanted in PILOT:
            for kind, inputs in (("value", preference(t, q, unit, PROBES)), ("role", role(t, q, unit))):
                start = perf_counter()
                margins = contrast(packed(p, *inputs))
                print(q, wanted, kind, *[round(x,4) for x in margins],
                      "selected", "max" if sum(margins)>0 else "min", "ms", round(1000*(perf_counter()-start),3))
