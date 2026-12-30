"""Offline checks for matched-prefix schedules."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prefix_review import order,validate
from prefix_run import schedule


def fixture():
    state=dict(gpu=0,pressure=1,swapouts=0,free_pages=10,load=1.)
    for r in range(6):
        for mode in order(r):
            jobs=[list(v) for v in schedule(r)]
            times=[]
            for k,i in jobs:
                v=[12.,11.,10.]
                if mode in ("sample","old"):
                    v+=([9.,0.,0.,1.] if k==1 else [1.,0.,8.,1.])
                times.append(v)
            yield dict(round=r,mode=mode,jobs=jobs,times=times,before=state,after=state)


class Match(unittest.TestCase):
    def test_coverage(self):
        rows=list(fixture())
        self.assertEqual(len(validate(rows)),144)
        with self.assertRaisesRegex(ValueError,"launch order"):validate(rows[:-1])

    def test_order(self):
        rows=list(fixture())
        rows[0]["jobs"][0][1]+=1
        with self.assertRaisesRegex(ValueError,"prefix order"):validate(rows)

    def test_short_interleave(self):
        from paired_first_review import jobs,validate as validate_first
        rows=[[s,j,i,{mode:[12.,11.,10.] for mode in order}]
              for s in range(6) for j,i,order in jobs(s)]
        validate_first(rows)
        rows[0][3]=dict(reversed(list(rows[0][3].items())))
        with self.assertRaisesRegex(ValueError,"interleave schedule"):validate_first(rows)

    def test_reject_mixed_workers(self):
        from paired_review import launches
        rows=list(fixture())
        with self.assertRaisesRegex(ValueError,"launch order"):validate(rows,launches)

    def test_first(self):
        rows=list(fixture())
        next(x for x in rows if x["mode"]=="sample")["times"][0][5]=1.
        with self.assertRaisesRegex(ValueError,"phase span"):validate(rows)


if __name__=="__main__":
    unittest.main()
