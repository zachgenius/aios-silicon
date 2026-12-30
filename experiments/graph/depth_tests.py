"""Test matched sampling, one-step controls and corrupted E400 records offline."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from depth_review import GROUPS,SHAPES,schedule,review


def trials():
    durations={"rank":10,"separate":4,"depth":5}
    return [[r,i,m,SHAPES[i%7],[durations[m]]*3] for modes in GROUPS for r,i,m in schedule(modes)]


class DepthTests(unittest.TestCase):
    def test_balance(self):
        for modes in GROUPS:
            records=list(schedule(modes))
            for i in {j for r,j,m in records}:
                seen=[tuple(m for rr,j,m in records if rr==r and j==i) for r in range(6)]
                self.assertCountEqual(seen,list(permutations(modes))*(3 if len(modes)==2 else 1))

    def test_ratio(self):
        data=trials()
        with redirect_stdout(StringIO()) as output:
            review(data)
        self.assertEqual(len(data),108)
        self.assertEqual(output.getvalue().count("ratio 2.0 wins 12 of 12"),12)
        self.assertEqual(output.getvalue().count("ratio 0.8 wins 0 of 12"),3)

    def test_incomplete(self):
        rows=trials()
        for bad in (rows[::-1],rows[:-1],rows+[rows[0]]):
            with self.assertRaises(ValueError):review(bad)
        rows[0][-1][0]=float("inf")
        with self.assertRaises(ValueError):review(rows)


if __name__=="__main__":
    unittest.main()
