"""Offline E404 coverage, masked rows, split-K and paired schedule checks."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_matrix_plan import geometry,lane,shader
from branch_matrix_review import ENGINES,schedule,report,ready


class MatrixTests(unittest.TestCase):
    def test_lane_cover(self):
        for live in ({0,1,2,3},set(range(8)),{1,5,7},set()):
            writes=[(r,c+v) for r,c in map(lane,range(32)) if r in live for v in (0,1)]
            self.assertCountEqual(writes,[(r,c) for r in live for c in range(8)])

    def test_controls(self):
        self.assertTrue(ready([1000,115,118,117,116]))
        for samples in ([1,120,120,120,160],[1,140,140,140,140],[1,2,3],[1,1,1,1,float("nan")]):
            self.assertFalse(ready(samples))

    def test_split(self):
        for rows,k in ((16,1024),(1024,3584),(248320,1024)):
            parts,n=geometry(rows,k,46000896)
            self.assertEqual(n*8//(32*parts),rows)
            self.assertCountEqual([j+t for part in range(parts) for j in range(part*8,k,parts*8)
                                   for t in range(8)],range(k))
            self.assertEqual(parts==4,"threadgroup_barrier" in shader(rows,k,46000896)[0])
            if parts==4:self.assertEqual(n%128,0)

    def test_reject(self):
        for args in ((7,128,4096),(8,127,4096),(8,128,511),(8,128,256),(8,128,2**30)):
            with self.assertRaises(ValueError):
                geometry(*args)

    def test_balance(self):
        for rev in (0,1):
            for width,expected in ((4,128),(8,96)):
                samples=list(schedule(width,rev))
                self.assertEqual(len(samples),expected)
                for i in {j for _,j,_ in samples}:
                    orders=[[m for r,j,m in samples if j==i and r==a] for a in range(4)]
                    for slot in zip(*orders):
                        self.assertCountEqual(slot,ENGINES)
                    self.assertCountEqual([(a,b) for row in orders for a,b in zip(row,row[1:])],
                                          permutations(ENGINES,2))

    def test_audit(self):
        rows=[[r,i,m,[1 if i>=8 else 7]*3] for b in (4,8) for r,i,m in schedule(b,0)]
        out=StringIO()
        with redirect_stdout(out):
            report(rows,0)
            for bad in (rows[:-1],rows[::-1],rows+rows[:1]):
                with self.assertRaises(ValueError):report(bad,0)
            for t in ([0]*3,[float("nan")]*3,[1,2,3],[9]*3):
                rows[0][-1]=t
                with self.assertRaises(ValueError):report(rows,0)
        self.assertIn("32/8/4 client extra n 8 ms 2.0 2.0 2.0 2.0",out.getvalue())


if __name__=="__main__":
    unittest.main()
