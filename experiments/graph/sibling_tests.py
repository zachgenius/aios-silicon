"""Check paired timing review without requiring model files."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sibling_review import LENGTHS,MODES,ORDERS,order,review,summarize


def trials(close):
    def row(m,i,r):
        return [r,m,i,LENGTHS[i%6],[[12,4,6][MODES.index(m)]]*3]
    if close:
        return [row(m,i,r) for r in range(6) for i in order(r) for m in ORDERS[(r+i)%6]]
    return [row(m,i,r) for r,ms in enumerate(ORDERS) for m in ms for i in order(r)]


class TestReview(unittest.TestCase):
    def test_ratios(self):
        for close in (True,False):
            data=trials(close)
            with redirect_stdout(StringIO()) as stream:
                review(data,close)
            self.assertEqual(stream.getvalue().count("serial/shared 3.0 wins 12 separate/shared 1.5 wins 12"),18)
            self.assertEqual(len(data),216)
            with redirect_stdout(StringIO()) as totals:
                summarize(data)
            self.assertIn("rank/separate 2.0 wins 72 of 72",totals.getvalue())

    def test_balance(self):
        rows=trials(True)
        for i in range(12):
            self.assertCountEqual([tuple(m for s,m,j,_,_ in rows if j==i and s==r)
                                   for r in range(6)],ORDERS)

    def test_invalid(self):
        data=trials(True)
        for invalid in (data[:-1],data[::-1],trials(False)):
            with self.assertRaises(ValueError):review(invalid,True)
        data[0][-1][1]=float("nan")
        with self.assertRaises(ValueError):review(data,True)


if __name__=="__main__":
    unittest.main()
