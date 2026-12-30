"""Offline E406 reduction coverage and trace checks."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_pick_review import check_stage,selection,verify_timing,widths
from branch_pick_order import MODES,schedule


class SelectorTests(unittest.TestCase):
    def test_partition(self):
        vocab=248320
        visits=bytearray(vocab)
        for part in range(128):
            for lane in range(128):
                for token in range(128*part+lane,vocab,128*128):
                    visits[token]+=1
        self.assertEqual(visits,b"\x01"*vocab)

    def test_order(self):
        for rev in (0,1):
            for j in range(10):
                orders=[[m for q,i,m in schedule(rev) if i==j and q==r] for r in range(3)]
                for column in zip(*orders):
                    self.assertCountEqual(column,MODES)
        self.assertEqual(widths(0),widths(1)[::-1])

    def test_stage(self):
        coarse=[1,4,3,10,1,0,6,0,0,0,1,2]
        self.assertEqual(check_stage(coarse,1,4,40)[-1],2)
        for i,value in ((0,2),(1,8),(2,4),(3,11),(4,-1),(9,1),(10,float("nan"))):
            row=coarse.copy()
            row[i]=value
            with self.assertRaises(ValueError):
                check_stage(row,1,4,40)
        with self.assertRaises(ValueError):
            check_stage(coarse,1,4,9)

    def test_mode(self):
        whole=[0,8,1,10,0,10,0,0,0,0,0,0]
        check_stage(whole,0,8,50)
        whole[5],whole[6]=0,10
        with self.assertRaises(ValueError):
            check_stage(whole,0,8,50)

    def test_durations(self):
        for t in ([0,0,0],[1,2,1],[1,1],[1,float("inf"),1]):
            with self.assertRaises(ValueError):
                verify_timing(t)

    def test_paired(self):
        rows=[[b,r,i,m,[2 if m==MODES[0] else 4,1,1]] for b in widths(0) for r,i,m in schedule(0)]
        out=StringIO()
        with redirect_stdout(out):
            selection(rows,0)
            for broken in (rows[1:],rows[::-1],rows+rows[:1]):
                with self.assertRaises(ValueError):
                    selection(broken,0)
            with self.assertRaises(ValueError):
                selection(rows,1)
        self.assertIn("wins 24 24 ms saved per level vs width 0.5",out.getvalue())
        self.assertIn("wins 6 6 ms saved per level vs width 0.25",out.getvalue())


if __name__=="__main__":
    unittest.main()
