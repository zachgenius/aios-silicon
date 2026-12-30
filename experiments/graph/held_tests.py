"""E393 schedule, timing and phase integrity tests. No model installation needed."""
from pathlib import Path
from itertools import permutations
from contextlib import redirect_stdout
from io import StringIO
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_boundary_review import report as boundary_report
from held_review import validate,review,ENGINES
from held_phase_review import group,report,order


def synthetic(test):
    sample=dict(load=1.,pressure=1,free_pages=100,swapouts=0,gpu=0)
    for r in range(8 if test=="pause" else 6):
        if test=="phases":
            modes=order(r)
        else:
            modes=list(permutations(ENGINES))[(0,5,3,1,4,2,4,2)[r]]
        for m in modes:
            row=dict(test=test,round=r,before=sample,after=sample)
            ids=[(r+i)%8 for i in range(8)]
            if r%2:ids.reverse()
            t=[12.,11.,10.]
            if test=="phases":
                if m in ("old","sample"):t.extend([1.,0.,8.,1.])
                row.update(mode=m,indices=ids,times=[list(t) for _ in ids])
            elif test=="pause":
                row.update(engine=m,prompt=r,windows=[
                    dict(delay=d,times=t,setup=t,elapsed=d*1000.,state=sample)
                    for d in ((30,5) if r%2 else (5,30))])
            else:
                row.update(engine=m,order=ids+ids[4:]+ids[:4],times=[list(t) for _ in range(16)],wall=192.)
            yield row


class Checks(unittest.TestCase):
    def test_complete(self):
        with redirect_stdout(StringIO()):
            for name in ("stream","pause"):review(list(synthetic(name)))
            rows=list(synthetic("phases"))
            self.assertEqual(len(group(rows)),48)
            report(rows)

    def test_block_pairing(self):
        rows=list(synthetic("stream"))
        with self.assertRaisesRegex(ValueError,"coverage"):validate(rows[:-1])
        rows[0]["order"][0]=1
        with self.assertRaisesRegex(ValueError,"order"):validate(rows)

    def test_elapsed(self):
        rows=list(synthetic("stream"))
        rows[0]["wall"]=191.5
        with self.assertRaisesRegex(ValueError,"stream wall"):validate(rows)
        rows[0]["times"][0][2]=float("nan")
        with self.assertRaisesRegex(ValueError,"duration"):validate(rows)

    def test_delay(self):
        rows=list(synthetic("pause"))
        rows[0]["windows"][0]["elapsed"]=4999.
        with self.assertRaisesRegex(ValueError,"arrival"):validate(rows)
        rows[0]["windows"].reverse()
        with self.assertRaisesRegex(ValueError,"order"):validate(rows)

    def test_boundary(self):
        rows=[]
        for x in synthetic("pause"):
            r=x["round"]
            if x["engine"]!="base":continue
            for w in x["windows"]:
                w["delay"]=1.5 if w["delay"]==5 else 5
                w["elapsed"]=w["delay"]*1000
                w["setup"]=[13.,12.,10.,9.,0.,0.,1.,.5,1.,0.,.5,.5,0.,.5,.1]
                w["times"]=[13.,12.,10.,1.,0.,8.,1.,.5,1.,0.,.5,.5,0.,.5,.1]
            for e in (("off","queue") if r%4 in (0,3) else ("queue","off")):
                rows.append(dict(x,prompt=r,policy=e))
        with redirect_stdout(StringIO()):boundary_report(rows)
        rows[0]["windows"][0]["times"][11]+=5.
        with self.assertRaisesRegex(ValueError,"timestamp coverage"):boundary_report(rows)

    def test_phase_control(self):
        rows=list(synthetic("phases"))
        with self.assertRaisesRegex(ValueError,"launch order"):group(rows[1:])
        probe=next(x for x in rows if x["mode"]=="sample")
        probe["times"][2][5]+=.25
        with self.assertRaisesRegex(ValueError,"phase span"):group(rows)


if __name__=="__main__":
    unittest.main()
