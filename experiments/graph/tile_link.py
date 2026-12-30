"""E342. Link tile images, then check the first two tile boundaries."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_profile import audit
from hybrid_replay import CASES,check,link,run

BASE = Path("build/capture")


def image(width,stage="candidate"):
    p = Path((BASE/f"tile{width}-{stage}").read_text().strip())
    check(json.loads((p/"tile.json").read_text())["width"]==width,"tile width")
    return p


def main(stage="candidate",widths=(2,4)):
    check(sys.flags.no_site and sys.flags.isolated,"use isolated mode")
    ids,gold = CASES[0]
    prompt = ids+gold
    for width in widths:
        p = image(width,stage)
        print("linking",p)
        link(p,scheduled=True,tile=True,audit=True)
        link(p,scheduled=True,tile=True)
        rows = [(prompt[:n],1,64,248044) for n in (1,width+1,2*width+1)]
        results = iter(audit([(mode,*r) for r in rows for mode in (0,1)],p))
        for r in rows:
            a,b = next(results),next(results)
            print("width",width,"length",len(r[0]),"baseline",a[:2],"tile",b[:2])
            check(a[:2]==b[:2],"bank or logits differ")
        check(run([(ids,len(gold),64,248044)],p/"generate")[0][0]==gold,"continuation")
    print("PASS linked images at both tile boundaries")


if __name__=="__main__":
    main()
