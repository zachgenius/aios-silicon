"""E405. Offline safeguards for width selection and held-out measurements."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import branch_width_curve_review as sweep
from branch_width_review import modes,schedule,report,validate_checks


class WidthTests(unittest.TestCase):
    def test_opposite_controls(self):
        self.assertEqual(modes(4)[2],"branch_mm")
        self.assertEqual(modes(8)[2],"branch_reg")
        with self.assertRaises(ValueError):
            modes(2)

    def test_balance(self):
        for b in (4,8):
            for reverse in (0,1):
                data=list(schedule(b,reverse))
                self.assertEqual(len(data),128)
                for i in range(8):
                    orders=[[m for _,r,j,m in data if (r,j)==(q,i)] for q in range(4)]
                    for col in zip(*orders):
                        self.assertCountEqual(col,modes(b))
                    self.assertCountEqual([(x,y) for order in orders for x,y in zip(order,order[1:])],
                                          permutations(modes(b),2))

    def test_held_checks(self):
        lines="".join(f"verified {b} {i} {8+i} llama exact True\n" for b in (4,8) for i in range(8))
        validate_checks(lines)
        for bad in (lines.replace("True","False",1),lines+lines,lines.replace(" 4 0 "," 4 1 ")):
            with self.assertRaises(ValueError):
                validate_checks(bad)

    def test_review(self):
        rows=[[b,r,i,m,[1 if m=="branch_width" else 2,1,1]]
              for width in (4,8) for b,r,i,m in schedule(width,0)]
        out=StringIO()
        with redirect_stdout(out):
            report(rows,0)
            for bad in (rows[1:],rows[::-1],rows+rows[:1]):
                with self.assertRaises(ValueError):report(bad,0)
            with self.assertRaises(ValueError):report(rows,1)
            for t in ([1,2,1],[1,1,float("nan")],[1,1],[1,1,0]):
                rows[0][-1]=t
                with self.assertRaises(ValueError):report(rows,0)
        self.assertIn("selected/peer 0.5 0.5 0.5 wins 32 32 32",out.getvalue())

    def test_depth_balance(self):
        rows=[]
        for b in (8,4):
            order=list(sweep.schedule(b))
            self.assertEqual(len(order),64)
            prompts,levels=sweep.shape(b)
            for j in prompts:
                for k in levels:
                    first=[m for i,n,_,m in order[::2] if (i,n)==(j,k)]
                    self.assertCountEqual(first,["aios","default"]*2)
            rows.extend([*item,[2,1,1]] for item in order)
        with redirect_stdout(StringIO()):
            sweep.report(rows)
            with self.assertRaises(ValueError):sweep.report(rows[:-1])


if __name__=="__main__":
    unittest.main()
