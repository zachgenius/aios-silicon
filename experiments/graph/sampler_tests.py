"""Offline E407 scheduling, coverage, stop and bad measurement checks."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sampler_order import MODES,schedule,deep_order
from sampler_review import audit,widths
from sampler_depth_review import audit as deep_audit
from sampler_boundary import stop_case


class SamplerTests(unittest.TestCase):
    def test_balanced(self):
        for rev in (0,1):
            for j in range(10):
                order=[[m for a,i,m in schedule(rev) if (a,i)==(r,j)] for r in range(4)]
                for row in order:
                    self.assertCountEqual(row,MODES)
                for col in zip(*order,strict=True):
                    self.assertCountEqual(col,MODES)

    def test_depth(self):
        for b in (4,8):
            for rev in (0,1):
                for j in range(4):
                    conditions=[]
                    for r in range(4):
                        row=[(k,m) for a,i,k,m in deep_order(b,rev) if (a,i)==(r,j)]
                        self.assertCountEqual(row,[(k,m) for m in ("aios","backend") for k in (1,64//b-1)])
                        self.assertEqual(row[0][1],row[1][1])
                        self.assertEqual(row[2][1],row[3][1])
                        conditions.append(row[0])
                    self.assertEqual(len(Counter(conditions)),4)

    def test_trial_order(self):
        for rev in (0,1):
            rows=[[b,*s,[4,3,2]] for b in widths(rev) for s in schedule(rev)]
            self.assertEqual(len(audit(rows,rev,10)),320)
            for bad in (rows[:-1],rows[::-1],[rows[0]]+rows):
                with self.assertRaises(ValueError):
                    audit(bad,rev,10)

    def test_depth_timing(self):
        rows=[[b,*s,[4,3,2]] for b in widths(0) for s in deep_order(b,0)]
        self.assertEqual(len(deep_audit(rows,0)),128)
        for timing in ([4,3,3],[4,3,-1],[4,float("nan"),1],[2,3,1]):
            rows[0][-1]=timing
            with self.assertRaises(ValueError):
                deep_audit(rows,0)

    def test_stop(self):
        gold=[(1,0,[8,9,2,1,5,5,6]),(3,0,[8,9,4,2,1,3,7])]
        eos,expected=stop_case(gold,7)
        self.assertEqual(eos,5)
        self.assertEqual(expected[0][2],[8,9,2,1,5])
        self.assertEqual(expected[1],gold[1])
        with self.assertRaises(ValueError):
            stop_case(gold[:1],7)


if __name__=="__main__":
    unittest.main()
